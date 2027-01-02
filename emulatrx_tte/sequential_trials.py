"""Synthetic-only, discrete-time sequential target trials.

Input remains in memory; public artifacts contain only aggregate diagnostics.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.special import expit

from ._common import (
    ContractError,
    GateBlockedError,
    atomic_publish,
    atomic_write_bytes,
    atomic_write_text,
    check_synthetic_execution_guard,
    is_sequential_trials_enabled,
    is_strict_number,
    json_bytes,
    read_strict_json,
)
from ._convergence import convergence_trace_scope, handle_optimizer_convergence

IDS = frozenset(('synthetic_case_id','subject_id','__subject_id','subject_identifier','patient_id','patient_identifier','deid_patient_id','person_id','record_id','case_no','mrn','id'))
LEAK = re.compile(r'(?i)(?<![A-Za-z0-9])(?:SYN|SIM)-[A-Za-z0-9_*-]+')
BAD_KEYS = frozenset(('rows','person_trials','patients','subjects','subject_ids','raw_records'))
FUTURE = re.compile(r'(?i)(?:(?:^|_)lead_|next_period|future_)')
DEFAULTS = {'min_cluster_ess_per_arm':30.0,'min_total_primary_events':10,'positivity_epsilon':1e-4,'max_pre_truncation_stabilized_weight':20.0,'max_clipped_fraction':0.02,'max_abs_smd':0.10}
RANGES = {'min_cluster_ess_per_arm':(30.,500.),'min_total_primary_events':(10,200),'positivity_epsilon':(1e-5,.05),'max_pre_truncation_stabilized_weight':(5.,50.),'max_clipped_fraction':(0.,.05),'max_abs_smd':(0.,.10)}


def enabled():
    if not is_sequential_trials_enabled():
        raise ContractError('SEQUENTIAL_TRIALS_DISABLED','Sequential trials are disabled')


def validate_sequential_protocol(protocol: dict) -> dict:
    enabled()
    if not isinstance(protocol, dict):
        raise ContractError('SEQUENTIAL_TRIALS_SYNTHETIC_ONLY','data_mode must be synthetic_only')
    _safe_public(protocol)
    if protocol.get('data_mode') != 'synthetic_only':
        raise ContractError('SEQUENTIAL_TRIALS_SYNTHETIC_ONLY','data_mode must be synthetic_only')
    outcome = protocol.get('outcome')
    dep = outcome.get('surveillance_dependency') if isinstance(outcome,dict) else None
    if dep not in ('hard_clinical_event','visit_detected_asymptomatic'):
        raise ContractError('MISSING_PRESPECIFIED_SURVEILLANCE_GATE','outcome.surveillance_dependency must be prespecified')
    if dep == 'visit_detected_asymptomatic':
        ratio = outcome.get('max_visit_rate_ratio')
        if not is_strict_number(ratio) or not 1 < float(ratio) <= 3:
            raise ContractError('MISSING_PRESPECIFIED_SURVEILLANCE_GATE','outcome.max_visit_rate_ratio must be explicitly set in (1,3]')
    for key,lo,hi in (('enrollment_periods',2,12),('trial_followup_periods',2,24)):
        v=protocol.get(key)
        if type(v) is not int or not lo <= v <= hi:
            raise ContractError('INVALID_SEQUENTIAL_PROTOCOL',f'{key} must be integer in [{lo},{hi}]')
    covs=protocol.get('covariates',{})
    if not isinstance(covs,dict):
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','covariates must be a mapping')
    for name, spec in covs.items():
        if FUTURE.search(name) or not isinstance(spec,dict):
            raise ContractError('FUTURE_COVARIATE_IN_ELIGIBILITY',f'invalid covariate {name}')
        offset=spec.get('assessed_period_offset')
        if not is_strict_number(offset) or float(offset)>0 or int(offset)!=float(offset):
            raise ContractError('FUTURE_COVARIATE_IN_ELIGIBILITY',f'{name} must have finite nonpositive integer assessed_period_offset')
    rules=protocol.get('period_eligibility',{})
    if not isinstance(rules,dict) or any(k not in covs or FUTURE.search(k) for k in rules):
        raise ContractError('FUTURE_COVARIATE_IN_ELIGIBILITY','eligibility variables must be declared covariates')
    for name, rule in rules.items():
        if not isinstance(rule,dict) or not set(rule).issubset({'min','max'}) or any(not is_strict_number(v) for v in rule.values()):
            raise ContractError('INVALID_SEQUENTIAL_PROTOCOL',f'invalid eligibility rule {name}')
    for key,(lo,hi) in RANGES.items():
        val=protocol.get(key,DEFAULTS[key])
        if not is_strict_number(val) or (key=='min_total_primary_events' and type(val) is not int) or not lo <= float(val) <= hi or (key=='max_abs_smd' and val==0):
            raise ContractError('INVALID_SEQUENTIAL_PROTOCOL',f'{key} outside ({lo},{hi}]')
    if 'weight_truncation_cap' in protocol:
        cap=protocol['weight_truncation_cap']
        if not is_strict_number(cap) or not 2 <= cap <= 50 or cap>protocol.get('max_pre_truncation_stabilized_weight',20.):
            raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','weight_truncation_cap must be in [2,50] and no greater than the maximum weight')
    if protocol.get('weighting','overlap') not in ('overlap','siptw') or protocol.get('estimand','itt').lower() not in ('itt','per_protocol'):
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','weighting must be overlap or siptw; estimand must be itt or per_protocol')
    for c in outcome.get('competing_event_codes',[]):
        if type(c) is not int or c<2:
            raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','competing event codes must be integers >=2')
    if 'dgp_treatment_log_odds' in protocol and (not is_strict_number(protocol['dgp_treatment_log_odds']) or not -3 <= float(protocol['dgp_treatment_log_odds']) <= 3):
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','dgp_treatment_log_odds must be finite in [-3,3]')
    if 'dgp_frailty_scale' in protocol and (not is_strict_number(protocol['dgp_frailty_scale']) or not 0 <= float(protocol['dgp_frailty_scale']) <= 3):
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','dgp_frailty_scale must be finite in [0,3]')
    return protocol


def read_person_period(path: Path, protocol: dict) -> list[dict]:
    validate_sequential_protocol(protocol)
    try:
        with Path(path).open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            names=reader.fieldnames or []
            lower={x.lower():x for x in names}
            ids=[x for x in names if x.lower() in IDS]
            if not ids:
                raise ContractError('SEQUENTIAL_TRIALS_SYNTHETIC_ONLY','a recognized SYN-* subject ID column is required')
            for x in names:
                if FUTURE.search(x):
                    raise ContractError('FUTURE_COVARIATE_IN_ELIGIBILITY',f'future column {x}')
                if x.lower().endswith(('__assessed_period_offset','__assessed_day_offset')):
                    continue
            required={'period','treatment','event','censored'}
            if not required.issubset(lower):
                raise ContractError('INVALID_SEQUENTIAL_COHORT','missing required person-period column')
            data=[]
            for row in reader:
                if any(not re.fullmatch(r'SYN-[A-Za-z0-9_-]+',str(row[x] or '')) for x in ids):
                    raise ContractError('SEQUENTIAL_TRIALS_SYNTHETIC_ONLY','non SYN-* value in recognized subject ID column')
                for key,val in row.items():
                    if key and key.lower().endswith(('__assessed_period_offset','__assessed_day_offset')):
                        try: n=float(val)
                        except (TypeError,ValueError): n=math.nan
                        if not math.isfinite(n) or n>0:
                            raise ContractError('FUTURE_COVARIATE_IN_ELIGIBILITY',f'invalid assessment offset in {key}')
                try:
                    rec={'subject_id':row[ids[0]]}
                    for key in required: rec[key]=int(row[lower[key]])
                    for key in protocol.get('covariates',{}): rec[key]=float(row[key])
                    if 'visit_observed' in lower:
                        rec['visit_observed']=int(row[lower['visit_observed']])
                        rec['_visit_kind']='indicator'
                    elif 'visit_count' in lower:
                        rec['visit_observed']=float(row[lower['visit_count']])
                        rec['_visit_kind']='count'
                except (KeyError,TypeError,ValueError) as exc:
                    raise ContractError('INVALID_SEQUENTIAL_COHORT','invalid required value') from exc
                bad_visit=('visit_observed' in rec and (not math.isfinite(rec['visit_observed']) or (rec['_visit_kind']=='indicator' and rec['visit_observed'] not in (0,1)) or (rec['_visit_kind']=='count' and rec['visit_observed']<0)))
                if rec['period']<0 or rec['treatment'] not in (0,1) or rec['event']<0 or rec['censored'] not in (0,1) or bad_visit or any(not math.isfinite(rec[k]) for k in protocol.get('covariates',{})):
                    raise ContractError('INVALID_SEQUENTIAL_COHORT','invalid person-period value')
                data.append(rec)
    except (OSError,UnicodeError,csv.Error) as exc:
        raise ContractError('INVALID_SEQUENTIAL_COHORT',str(exc)) from exc
    data.sort(key=lambda r:(r['subject_id'],r['period']))
    if not data: raise ContractError('INVALID_SEQUENTIAL_COHORT','empty cohort')
    last={};terminal=set(); declared={0,1,*protocol['outcome'].get('competing_event_codes',[])}
    for rec in data:
        sid=rec['subject_id']; p=rec['period']
        if sid not in last and p!=0: raise ContractError('INVALID_SEQUENTIAL_COHORT','each subject history must start at period 0')
        if sid in last and p!=last[sid]+1: raise ContractError('INVALID_SEQUENTIAL_COHORT','periods must be unique and contiguous')
        if sid in terminal: raise ContractError('INVALID_SEQUENTIAL_COHORT','row follows a terminal event or censoring')
        if rec['event'] not in declared: raise ContractError('INVALID_SEQUENTIAL_COHORT','undeclared event code')
        if rec['event'] and rec['censored']: raise ContractError('INVALID_SEQUENTIAL_COHORT','event and censoring cannot coincide')
        if rec['event'] or rec['censored']: terminal.add(sid)
        last[sid]=p
    return data


def stack_trials(data: list[dict], protocol: dict) -> tuple[list[dict],list[dict]]:
    by={}
    for r in data: by.setdefault(r['subject_id'],[]).append(r)
    starts=[]; follow=[]
    M=protocol['enrollment_periods']; K=protocol['trial_followup_periods']; rules=protocol.get('period_eligibility',{})
    for sid,trajectory in by.items():
        indexed={r['period']:r for r in trajectory}; excluded=False
        for m in range(M):
            r=indexed.get(m)
            if r is None: continue
            if excluded: break
            ok=True; x={}
            for name,spec in protocol.get('covariates',{}).items():
                assessment=indexed.get(m+int(spec['assessed_period_offset']))
                if assessment is None: ok=False; break
                x[name]=assessment[name]
            if ok:
                for name,rule in rules.items():
                    if ('min' in rule and x[name]<rule['min']) or ('max' in rule and x[name]>rule['max']): ok=False
            if ok:
                start={'subject_id':sid,'m':m,'a':r['treatment'],'x':x,'trajectory':indexed}
                starts.append(start)
                for u in range(K):
                    cur=indexed.get(m+u)
                    if cur is None: break
                    if protocol.get('estimand','itt').lower()=='per_protocol' and u>0 and cur['treatment']!=r['treatment']:
                        break
                    follow.append({'start':len(starts)-1,'u':u,'event':cur['event'],'censored':cur['censored'],'visit':cur.get('visit_observed'),'treatment':cur['treatment']})
                    if cur['event'] or cur['censored']: break
            if r['event'] or r['censored'] or r['treatment']: excluded=True
    if not starts: raise GateBlockedError('SEQUENTIAL_SPARSE_EFFECTIVE_SAMPLE','no eligible starts')
    return starts,follow


def _has_weighted_binary_complete_separation(z, y, w):
    pos = w > 0.0
    if not np.any(pos) or not np.all(np.isfinite(z[pos])):
        return False
    yp = y[pos]
    if not np.all((yp == 0.0) | (yp == 1.0)):
        return False
    if not (np.any(yp == 0.0) and np.any(yp == 1.0)):
        return False
    return bool(np.all(((2.0 * yp - 1.0) * z[pos]) > 0.0))


def _logistic_fit(X,y,w=None,*,maxiter=300,gtol=1e-7):
    from scipy.optimize import minimize
    X_arr=np.asarray(X,float);y_arr=np.asarray(y,float)
    w_arr=np.ones(len(y_arr),float) if w is None else np.asarray(w,float)
    width=X_arr.shape[1] if X_arr.ndim==2 else 0
    if (
        X_arr.ndim!=2 or y_arr.ndim!=1 or w_arr.ndim!=1
        or len(X_arr)==0 or len(X_arr)!=len(y_arr) or len(X_arr)!=len(w_arr)
        or not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(y_arr)) or not np.all(np.isfinite(w_arr))
    ):
        handle_optimizer_convergence(
            estimator='sequential_trials.logistic_mle',method='BFGS',
            converged=False,nit=0,grad_norm=float('nan'),param_norm=0.0,
            optimizer_status=3,optimizer_message='Non-finite or invalid design matrix, response, or weights',
        )
        return np.zeros(max(width,1),float)
    scale=float(np.sum(w_arr))
    if not math.isfinite(scale) or scale<=0.0 or np.any(w_arr<0.0):
        handle_optimizer_convergence(
            estimator='sequential_trials.logistic_mle',method='BFGS',
            converged=False,nit=0,grad_norm=float('nan'),param_norm=0.0,
            optimizer_status=3,optimizer_message='Non-positive or invalid total weight sum in logistic MLE',
        )
        return np.zeros(width,float)
    def loss(b):
        z=X_arr@b;p=expit(z)
        terms=np.where(z>=0.0,np.logaddexp(0.0,-z)+(1.0-y_arr)*z,np.logaddexp(0.0,z)-y_arr*z)
        return float(np.dot(terms,w_arr))/scale,(X_arr.T@(w_arr*(p-y_arr)))/scale
    fit=minimize(loss,np.zeros(width),jac=True,method='BFGS',options={'gtol':gtol,'maxiter':int(maxiter)})
    beta=np.asarray(fit.x,float)
    nit=int(getattr(fit,'nit',0))
    status=int(getattr(fit,'status',0 if fit.success else 2))
    message=str(getattr(fit,'message',''))
    fit_jac=getattr(fit,'jac',None)
    jac_finite=True if fit_jac is None else bool(np.all(np.isfinite(np.asarray(fit_jac,float))))
    if np.all(np.isfinite(beta)):
        nll,grad=loss(beta)
        z_cur=X_arr@beta
    else:
        nll=float('nan');grad=np.full_like(beta,np.nan);z_cur=np.full(len(X_arr),np.nan)
    finite_all=bool(np.all(np.isfinite(beta)) and jac_finite and math.isfinite(nll) and np.all(np.isfinite(grad)) and np.all(np.isfinite(z_cur)))
    grad_norm=float(np.max(np.abs(grad))) if np.all(np.isfinite(grad)) else float('nan')
    separated=bool(finite_all and _has_weighted_binary_complete_separation(z_cur,y_arr,w_arr))
    converged=bool(fit.success and finite_all and not separated and grad_norm<=max(gtol,1e-6))
    if (not converged) and finite_all and (not separated) and status==2 and nit<int(maxiter) and grad_norm<=1e-4:
        for _ in range(10):
            if grad_norm<=gtol:
                converged=True;status=0;message='Optimization terminated successfully after exact Newton polish'
                break
            p_cur=expit(z_cur)
            wt=w_arr*p_cur*(1.0-p_cur)
            H=(X_arr*(wt/scale)[:,None]).T@X_arr
            try: step=np.linalg.solve(H,grad)
            except np.linalg.LinAlgError: break
            if not np.all(np.isfinite(step)): break
            alpha=1.0;improved=False
            while alpha>=1e-6:
                cand=beta-alpha*step
                cand_nll,cand_grad=loss(cand)
                if math.isfinite(cand_nll) and np.all(np.isfinite(cand_grad)):
                    cand_gn=float(np.max(np.abs(cand_grad)))
                    if cand_nll<=nll+1e-11 and cand_gn<grad_norm:
                        beta=cand;nll=cand_nll;grad=cand_grad;grad_norm=cand_gn;z_cur=X_arr@beta;nit+=1;improved=True
                        break
                alpha*=0.5
            if not improved: break
        if np.all(np.isfinite(z_cur)) and _has_weighted_binary_complete_separation(z_cur,y_arr,w_arr):
            separated=True;converged=False
        elif np.all(np.isfinite(beta)) and np.all(np.isfinite(grad)) and grad_norm<=gtol:
            converged=True;status=0;message='Optimization terminated successfully after exact Newton polish'
    finite_all=bool(np.all(np.isfinite(beta)) and jac_finite and math.isfinite(nll) and np.all(np.isfinite(grad)) and np.all(np.isfinite(z_cur)))
    param_norm=float(np.max(np.abs(beta))) if np.all(np.isfinite(beta)) else float('nan')
    if not finite_all:
        converged=False;status=3;message='Non-finite parameters, objective, or gradient in sequential logistic MLE'
    elif separated:
        converged=False;status=4;message='Complete linear separation detected (no finite unpenalized logistic MLE)'
    handle_optimizer_convergence(
        estimator='sequential_trials.logistic_mle',method='BFGS',
        converged=converged,nit=nit,grad_norm=grad_norm,param_norm=param_norm,
        optimizer_status=status,optimizer_message=message,
    )
    if not np.all(np.isfinite(beta)):
        beta=np.nan_to_num(beta,nan=0.0,posinf=35.0,neginf=-35.0)
    return beta


def _period_diagnostics(starts, A, M, w, protocol):
    cells=[]
    for m in range(protocol['enrollment_periods']):
        for a in (0,1):
            select=(M==m)&(A==a);count=int(np.sum(select));weights=w[select]
            cells.append({'period':m,'arm':a,'count':count,'ess':float(sum(weights)**2/sum(weights*weights)) if count else None})
    primary_hidden={j for j,c in enumerate(cells) if c['count']<5}
    companion_hidden=set()
    hidden_sum=sum(cells[j]['count'] for j in primary_hidden)
    if primary_hidden:
        candidates=sorted((j for j,c in enumerate(cells) if c['count']>=5),
                          key=lambda j:(0 if cells[j]['count']>=6 else 1,cells[j]['count'],cells[j]['period'],cells[j]['arm']))
        for j in candidates:
            if companion_hidden and hidden_sum>=len(primary_hidden)+5*len(companion_hidden)+1:
                break
            companion_hidden.add(j)
            hidden_sum+=cells[j]['count']
    hidden=primary_hidden|companion_hidden
    total=sum(c['count'] for c in cells)
    safe_total=not primary_hidden or (bool(companion_hidden) and hidden_sum>=len(primary_hidden)+5*len(companion_hidden)+1)
    public_total=total if safe_total else 'suppressed_complementary'
    for j in hidden:
        cells[j]['count']='<5' if cells[j]['count']<5 else 'suppressed_complementary'
        cells[j]['ess']=None
    return cells,public_total


def _check_ipcw_probability(probability, epsilon):
    if np.any(~np.isfinite(probability)) or np.any(np.asarray(probability)<=epsilon):
        raise GateBlockedError('SEQUENTIAL_POSITIVITY_VIOLATION','raw longitudinal IPCW probability below positivity threshold')


def _drop_zero_change_columns(full, baseline_width):
    keep=list(range(baseline_width))
    keep.extend(j for j in range(baseline_width,full.shape[1]) if np.any(np.abs(full[:,j])>1e-12))
    return full[:,keep]


def _check_pre_truncation_weights(raw_weights, protocol):
    maximum=float(np.max(raw_weights))
    max_w=protocol.get('max_pre_truncation_stabilized_weight',20.)
    if not math.isfinite(maximum) or maximum>max_w:
        raise GateBlockedError('WEIGHT_EXPLOSION_BLOCKED',f'pre-truncation maximum weight {maximum:.6g} exceeds {max_w:.6g}')
    soft_cap=protocol.get('weight_truncation_cap',min(10.,max_w*.5))
    fraction=float(np.mean(np.asarray(raw_weights)>soft_cap))
    if fraction>protocol.get('max_clipped_fraction',.02):
        raise GateBlockedError('WEIGHT_EXPLOSION_BLOCKED',f'candidate clipped fraction {fraction:.6g} exceeds {protocol.get("max_clipped_fraction",.02):.6g}')
    return maximum,fraction


def _visit_diagnostics(follow, fidx, A, u, W, protocol):
    visits=np.array([r['visit'] if r['visit'] is not None else np.nan for r in follow],float)
    pos=W>0
    rates={}
    for a in (0,1):
        mask=(A[fidx]==a)&pos
        rates[str(a)]=float(np.average(visits[mask],weights=W[mask])) if np.any(mask) and np.all(np.isfinite(visits[mask])) else None
    overall_vrr=math.inf if None in rates.values() or min(rates.values())<=0 else max(rates['1']/rates['0'],rates['0']/rates['1'])
    period_rates=[];finite=[]
    for t in range(protocol['trial_followup_periods']):
        cell={}
        for a in (0,1):
            mask=(A[fidx]==a)&(u==t)&pos
            cell[str(a)]=float(np.average(visits[mask],weights=W[mask])) if np.any(mask) and np.all(np.isfinite(visits[mask])) else None
        ratio=math.inf if None in cell.values() or min(cell.values())<=0 else max(cell['1']/cell['0'],cell['0']/cell['1'])
        period_rates.append({'followup_period':t,'rates':cell,'visit_rate_ratio':ratio if math.isfinite(ratio) else None})
        if math.isfinite(ratio): finite.append(ratio)
    dep=protocol['outcome']['surveillance_dependency']
    return {'rates':rates,'visit_rate_ratio':overall_vrr if math.isfinite(overall_vrr) else None,'overall_visit_rate_ratio':overall_vrr if math.isfinite(overall_vrr) else None,'overall_unidentifiable':not math.isfinite(overall_vrr),'max_period_visit_rate_ratio':max(finite) if finite else None,'zero_or_missing_visit_periods':[x['followup_period'] for x in period_rates if x['visit_rate_ratio'] is None],'by_followup_period':period_rates,'warning':bool(dep=='hard_clinical_event' and None not in rates.values() and overall_vrr>1.25)},overall_vrr


def _estimate(data, protocol, *, inference=True, tiers=True):
    check_synthetic_execution_guard()
    with convergence_trace_scope() as conv_trace:
        try:
            result=_estimate_impl(data,protocol,inference=inference,tiers=tiers)
        except GateBlockedError as exc:
            if conv_trace.has_failures:
                diag=dict(getattr(exc,'diagnostics',None) or {})
                diag.setdefault('optimizer_converged',False)
                diag.setdefault('optimizer_convergence_warnings',conv_trace.failures)
                exc.diagnostics=diag
            raise
        if conv_trace.has_failures:
            result['optimizer_converged']=False
            result['optimizer_convergence_warnings']=conv_trace.failures
        return result


def _estimate_impl(data, protocol, *, inference=True, tiers=True):
    check_synthetic_execution_guard()
    starts,follow=stack_trials(data,protocol)
    check_synthetic_execution_guard()
    cov=sorted(protocol.get('covariates',{})); n=len(starts); N=len({s['subject_id'] for s in starts})
    partial={'n_unique_subjects':N,'n_person_trial_periods':len(follow),'gate_status':'blocked'}
    def block(code,detail):
        exc=GateBlockedError(code,detail)
        exc.diagnostics=_safe_public(partial.copy())
        raise exc
    A=np.array([s['a'] for s in starts]); M=np.array([s['m'] for s in starts]); X0=np.array([[1.,s['m']/max(1,protocol['enrollment_periods']-1)]+[s['x'][c] for c in cov] for s in starts])
    if any(len(set(A[M==m]))<2 for m in set(M)):
        raise GateBlockedError('SEQUENTIAL_POSITIVITY_VIOLATION','propensity boundary or single-arm trial period')
    alpha=_logistic_fit(X0,A)
    e=expit(X0@alpha); eps=protocol.get('positivity_epsilon',1e-4)
    if np.any((e<=eps)|(e>=1-eps)):
        raise GateBlockedError('SEQUENTIAL_POSITIVITY_VIOLATION','propensity boundary or single-arm trial period')
    if protocol.get('weighting','overlap')=='overlap': w=np.where(A==1,1-e,e)
    else:
        nums={m:float(np.mean(A[M==m])) for m in set(M)}
        w=np.array([(nums[m] if a else 1-nums[m])/(p if a else 1-p) for m,a,p in zip(M,A,e)])
    partial['period_diagnostics'],partial['n_person_trials']=_period_diagnostics(starts,A,M,w,protocol)
    earliest_enrolled=int(min(M))
    if any(c['period'] in (0,earliest_enrolled) and not isinstance(c['count'],int) for c in partial['period_diagnostics']):
        partial['n_unique_subjects']='suppressed_complementary'
    ess={}; ids=np.array([s['subject_id'] for s in starts])
    events=len({starts[r['start']]['subject_id'] for r in follow if r['event']==1})
    partial['total_primary_events']=events
    if events<protocol.get('min_total_primary_events',10): block('SEQUENTIAL_INSUFFICIENT_EVENTS','primary events below threshold')
    smd={}
    for c in cov:
        v=np.array([s['x'][c] for s in starts]); mu=[]; var=[]
        for a in (0,1):
            z=v[A==a]; ww=w[A==a]; avg=np.average(z,weights=ww);mu.append(avg);var.append(np.average((z-avg)**2,weights=ww))
        smd[c]=float(abs(mu[1]-mu[0])/max(1e-12,math.sqrt((var[0]+var[1])/2)))
    smd_blocked=bool(smd and max(smd.values())>protocol.get('max_abs_smd',.10))
    partial['weighted_smd']=smd
    fidx=np.array([r['start'] for r in follow]); u=np.array([r['u'] for r in follow]); event=np.array([r['event'] for r in follow]); W=w[fidx].copy()
    retained=np.array([1-r['censored'] for r in follow])
    CT=None;CNum=None;eta=None;delta=None;cp=None;cn=None;AD=None;ANum=None;zeta=None;AY=None;gamma=None;den=None;numerator=None;adherence_keys=[]
    if len(set(retained))>1:
        CNum=np.array([[1.,float(A[j]),float(t)/max(1,protocol['trial_followup_periods']-1),float(M[j])/max(1,protocol['enrollment_periods']-1)]+[starts[j]['x'][c] for c in cov] for j,t in zip(fidx,u)])
        def _censor_delta_terms(j,t):
            deltas=[]
            for c in cov:
                idx=M[j]+t+int(protocol['covariates'][c]['assessed_period_offset'])
                deltas.append((starts[j]['trajectory'][idx][c]-starts[j]['x'][c]) if t>=1 and idx>=0 and idx in starts[j]['trajectory'] else 0.)
            return deltas+[float(A[j])*d for d in deltas]
        CT=np.array([list(base)+_censor_delta_terms(j,t) for base,j,t in zip(CNum,fidx,u)])
        CT=_drop_zero_change_columns(CT,CNum.shape[1])
        delta=_logistic_fit(CT,retained)
        eta=_logistic_fit(CNum,retained)
        cp=expit(CT@delta);cn=expit(CNum@eta)
        try: _check_ipcw_probability(cp,eps);_check_ipcw_probability(cn,eps)
        except GateBlockedError as exc: block(exc.code,str(exc).split(': ',1)[-1])
        running=np.ones(n)
        for h,(j,t) in enumerate(zip(fidx,u)):
            if retained[h]:
                running[j]*=cn[h]/cp[h]
                W[h]*=running[j]
            else:
                W[h]=0.0
                running[j]=0.0
    elif len(retained) and not np.all(retained):
        W[:]=0.0
    if protocol.get('estimand','itt').lower()=='per_protocol':
        adherence_features=[]; adherence_y=[]
        observed_keys={(r['start'],r['u']):j for j,r in enumerate(follow)}
        for j,s in enumerate(starts):
            for t in range(1,protocol['trial_followup_periods']):
                prior=s['trajectory'].get(s['m']+t-1); current=s['trajectory'].get(s['m']+t)
                if prior is None or current is None or prior['event'] or prior['censored']: break
                feature=[1.,float(s['a']),t/max(1,protocol['trial_followup_periods']-1),s['m']/max(1,protocol['enrollment_periods']-1)]+[s['x'][c] for c in cov]
                changing=[current[c]-s['x'][c] if int(protocol['covariates'][c]['assessed_period_offset'])==0 else (s['trajectory'].get(s['m']+t+int(protocol['covariates'][c]['assessed_period_offset'])) or current)[c]-s['x'][c] for c in cov]
                adherence_features.append((feature,feature+changing));adherence_y.append(int(current['treatment']==s['a']));adherence_keys.append((j,t))
                if current['treatment']!=s['a']: break
        if adherence_y:
            ANum=np.asarray([x[0] for x in adherence_features]);AD=_drop_zero_change_columns(np.asarray([x[1] for x in adherence_features]),ANum.shape[1]); AY=np.asarray(adherence_y)
            if len(set(AY))>1:
                gamma=_logistic_fit(AD,AY);den=expit(AD@gamma)
                zeta=_logistic_fit(ANum,AY);numerator=expit(ANum@zeta)
            else: den=np.ones(len(AY))
            if numerator is None: numerator=np.ones(len(AY))
            try: _check_ipcw_probability(den,eps);_check_ipcw_probability(numerator,eps)
            except GateBlockedError as exc: block(exc.code,str(exc).split(': ',1)[-1])
            cumulative=np.ones(n)
            for h,(j,t) in enumerate(adherence_keys):
                if AY[h]:
                    cumulative[j]*=numerator[h]/den[h]
                    pos=observed_keys.get((j,t))
                    if pos is not None: W[pos]*=cumulative[j]
    follow_ids=ids[fidx];follow_arm=A[fidx]
    cluster_index={sid:k for k,sid in enumerate(sorted(set(ids)))}
    follow_cluster=np.fromiter((cluster_index[sid] for sid in follow_ids),dtype=int,count=len(follow_ids))
    for a in (0,1):
        mask=follow_arm==a;sums=np.bincount(follow_cluster[mask],weights=W[mask],minlength=N);denom=float(sum(sums*sums));ess[str(a)]=float(sum(sums)**2/denom) if denom>0 else 0.0
    partial['ess_by_arm']=ess
    surveillance,overall_vrr=_visit_diagnostics(follow,fidx,A,u,W,protocol)
    partial['surveillance_diagnostics']=surveillance
    obs=retained==1
    active_w=W[obs] if np.any(obs) else W
    partial['max_pre_truncation_weight']=float(np.max(active_w))
    partial['clipped_fraction']=float(np.mean(active_w>protocol.get('weight_truncation_cap',min(10.,protocol.get('max_pre_truncation_stabilized_weight',20.)*.5))))
    try: _,clipped=_check_pre_truncation_weights(active_w,protocol)
    except GateBlockedError as exc: block(exc.code,str(exc).split(': ',1)[-1])
    if any(v<protocol.get('min_cluster_ess_per_arm',30.) for v in ess.values()): block('SEQUENTIAL_SPARSE_EFFECTIVE_SAMPLE','subject-level arm ESS below threshold')
    if smd_blocked: block('COVARIATE_IMBALANCE_BLOCKED','weighted covariate SMD exceeds threshold')
    ipcw_factors=W/w[fidx]
    dep=protocol['outcome']['surveillance_dependency']
    if dep=='visit_detected_asymptomatic' and (not math.isfinite(overall_vrr) or overall_vrr>protocol['outcome']['max_visit_rate_ratio']):
        block('SURVEILLANCE_BIAS_UNIDENTIFIABLE_OR_EXCEEDED','pooled visit rate ratio unavailable or exceeds prespecified limit')
    def outcome_row(a,t,s):
        tt=t/max(1,protocol['trial_followup_periods']-1);mm=s['m']/max(1,protocol['enrollment_periods']-1)
        return [1.,float(a),tt,*([tt*tt] if protocol['trial_followup_periods']>=3 else []),float(a)*tt,mm,*([mm*mm] if protocol['enrollment_periods']>=3 else [])]+[s['x'][c] for c in cov]
    Z=np.array([outcome_row(A[j],uu,starts[j]) for j,uu in zip(fidx,u)])
    codes=[1]+sorted(set(protocol['outcome'].get('competing_event_codes',[])) & set(event[obs])); betas=[_logistic_fit(Z[obs],(event[obs]==code).astype(float),W[obs]) for code in codes]
    def curves(beta_list):
        out=[]
        for a in (1,0):
            cif=np.zeros(n); survival=np.ones(n); history=[]
            for t in range(protocol['trial_followup_periods']):
                zz=np.array([outcome_row(a,t,s) for s in starts]); hz=np.array([expit(zz@b) for b in beta_list]); hz*=np.minimum(1.,.999/np.maximum(.999,np.sum(hz,axis=0)))
                cif+=survival*hz[0]; survival*=1-np.sum(hz,axis=0);history.append(float(np.average(cif,weights=w)))
            out.append(history)
        return out
    curve=curves(betas); mu=np.array([curve[0][-1],curve[1][-1]]); rd=float(mu[0]-mu[1]); rr=float(mu[0]/mu[1]) if mu[1]>0 else None
    result={**partial,'n_person_trials':partial['n_person_trials'],'surveillance_diagnostics':surveillance,'cif_by_arm':{'1':curve[0],'0':curve[1]},'risk_difference':rd,'risk_ratio':rr,'gate_status':'passed'}
    if inference:
        # Joint estimating equations: propensity, each cause-specific outcome, and two marginal CIFs.
        p=X0.shape[1]; q=Z.shape[1]; ids_unique=sorted(set(ids)); loc={sid:j for j,sid in enumerate(ids_unique)}; theta=np.concatenate([alpha]+betas+[mu]); L=len(theta)
        def scores(par, cluster_by_trial=False):
            aa=par[:p]; bb=[par[p+k*q:p+(k+1)*q] for k in range(len(codes))]; mm=par[-2:]
            ee=expit(X0@aa)
            if protocol.get('weighting','overlap')=='overlap': ww=np.where(A==1,1-ee,ee)
            else: ww=np.array([(nums[m] if a else 1-nums[m])/(v if a else 1-v) for m,a,v in zip(M,A,ee)])
            zscores=[Z*(ww[fidx]*ipcw_factors*( (event==code).astype(float)-expit(Z@b)))[:,None] for code,b in zip(codes,bb)]
            # Subject-level standardization contributions use each start's own counterfactual CIF.
            per=[]
            for a in (1,0):
                surv=np.ones(n); cf=np.zeros(n)
                for t in range(protocol['trial_followup_periods']):
                    zz=np.array([outcome_row(a,t,s) for s in starts]); hh=np.array([expit(zz@b) for b in bb]);hh*=np.minimum(1.,.999/np.maximum(.999,np.sum(hh,axis=0)));cf+=surv*hh[0];surv*=1-np.sum(hh,axis=0)
                per.append(ww*(cf-mm[1-a])/sum(ww))
            sc=np.zeros((n if cluster_by_trial else len(ids_unique),L)); loc={sid:j for j,sid in enumerate(ids_unique)}
            for j,s in enumerate(starts):
                k=j if cluster_by_trial else loc[s['subject_id']];sc[k,:p]+=X0[j]*(A[j]-ee[j]);sc[k,-2]+=per[0][j];sc[k,-1]+=per[1][j]
            for j,r in enumerate(follow):
                k=r['start'] if cluster_by_trial else loc[starts[r['start']]['subject_id']]
                for h,ss in enumerate(zscores): sc[k,p+h*q:p+(h+1)*q]+=ss[j]
            return sc
        base=scores(theta); jac=np.empty((L,L))
        for j in range(L):
            step=1e-5*max(1.,abs(theta[j])); plus=theta.copy();minus=theta.copy();plus[j]+=step;minus[j]-=step;jac[:,j]=(scores(plus).sum(axis=0)-scores(minus).sum(axis=0))/(2*step)
        def solve_joint(rhs):
            if protocol['enrollment_periods']==1:
                return np.linalg.pinv(jac,rcond=1e-10)@rhs
            return np.linalg.solve(jac,rhs)
        try: influence=-solve_joint(base.T).T
        except np.linalg.LinAlgError as exc: raise GateBlockedError('SEQUENTIAL_INFERENCE_UNSTABLE','joint score Jacobian is singular') from exc
        independent=-solve_joint(scores(theta,cluster_by_trial=True).T).T if n>1 else None
        # Add nuisance-score blocks for estimated longitudinal retention/adherence probabilities.
        nuisance=[]
        if delta is not None:
            dim=CT.shape[1]; nc=np.zeros((N,dim)); tc=np.zeros((n,dim)); sensitivity=np.zeros((len(follow),dim));running={}
            for h,j in enumerate(fidx):
                sid=starts[j]['subject_id'];contribution=CT[h]*(retained[h]-cp[h]);nc[loc[sid]]+=contribution;tc[j]+=contribution
                if retained[h]:
                    running[j]=running.get(j,np.zeros(dim))-(1-cp[h])*CT[h]
                    sensitivity[h]=running[j]
            nuisance.append((nc,tc,-CT.T@((cp*(1-cp))[:,None]*CT),sensitivity,None))
            dim=CNum.shape[1];score=np.zeros((N,dim));trial_score=np.zeros((n,dim));sens=np.zeros((len(follow),dim));running={}
            for h,j in enumerate(fidx):
                contribution=CNum[h]*(retained[h]-cn[h]);score[loc[starts[j]['subject_id']]]+=contribution;trial_score[j]+=contribution
                if retained[h]:
                    running[j]=running.get(j,np.zeros(dim))+(1-cn[h])*CNum[h]
                    sens[h]=running[j]
            hess=-CNum.T@((cn*(1-cn))[:,None]*CNum)
            nuisance.append((score,trial_score,hess,sens,None))
        if gamma is not None:
            dim=AD.shape[1];na=np.zeros((N,dim));ta=np.zeros((n,dim));sensitivity=np.zeros((len(follow),dim));step_map={}
            for h,(j,t) in enumerate(adherence_keys):
                sid=starts[j]['subject_id'];contribution=AD[h]*(AY[h]-den[h]);na[loc[sid]]+=contribution;ta[j]+=contribution
                if AY[h]: step_map.setdefault(j,[]).append((t,-(1-den[h])*AD[h]))
            for h,(j,t) in enumerate(zip(fidx,u)):
                sensitivity[h]=sum((v for tt,v in step_map.get(j,[]) if tt<=t),np.zeros(dim))
            nuisance.append((na,ta,-AD.T@((den*(1-den))[:,None]*AD),sensitivity,None))
            dim=ANum.shape[1];score=np.zeros((N,dim));trial_score=np.zeros((n,dim));sens=np.zeros((len(follow),dim));contrib={}
            for h,(j,t) in enumerate(adherence_keys):
                contribution=ANum[h]*(AY[h]-numerator[h]);score[loc[starts[j]['subject_id']]]+=contribution;trial_score[j]+=contribution
                if AY[h]: contrib.setdefault(j,[]).append((t,(1-numerator[h])*ANum[h]))
            for h,(j,t) in enumerate(zip(fidx,u)):
                for tt,v in contrib.get(j,[]):
                    if tt<=t: sens[h]+=v
            hess=-ANum.T@((numerator*(1-numerator))[:,None]*ANum)
            nuisance.append((score,trial_score,hess,sens,None))
        if protocol.get('weighting','overlap')=='siptw':
            periods=sorted(set(M));dim=len(periods);score=np.zeros((N,dim));trial_score=np.zeros((n,dim));sens_start=np.zeros((n,dim));hess=np.zeros((dim,dim))
            for k,m in enumerate(periods):
                mask=M==m;nu=nums[m];hess[k,k]=-int(sum(mask))
                for j in np.flatnonzero(mask):
                    contribution=A[j]-nu;score[loc[starts[j]['subject_id']],k]+=contribution;trial_score[j,k]+=contribution
                    sens_start[j,k]=1/nu if A[j] else -1/(1-nu)
            mu_cross=np.zeros((2,dim))
            for ai,a in enumerate((1,0)):
                surv=np.ones(n);cf=np.zeros(n)
                for t in range(protocol['trial_followup_periods']):
                    zz=np.array([outcome_row(a,t,s) for s in starts]);hh=np.array([expit(zz@b) for b in betas]);hh*=np.minimum(1.,.999/np.maximum(.999,np.sum(hh,axis=0)));cf+=surv*hh[0];surv*=1-np.sum(hh,axis=0)
                mu_cross[ai,:]=((w*(cf-mu[ai]))[:,None]*sens_start).sum(axis=0)/sum(w)
            nuisance.append((score,trial_score,hess,sens_start[fidx],mu_cross))
        for nuisance_score,nuisance_trial,nuisance_jac,sensitivity,mu_cross in nuisance:
            cross=np.zeros((L,nuisance_score.shape[1]))
            for h,code in enumerate(codes):
                residual=(event==code).astype(float)-expit(Z@betas[h])
                cross[p+h*q:p+(h+1)*q,:]=Z.T@((W*residual)[:,None]*sensitivity)
            if mu_cross is not None: cross[-2:,:]=mu_cross
            try:
                nuisance_if=-(np.linalg.pinv(nuisance_jac,rcond=1e-10)@nuisance_score.T).T
                influence-=solve_joint(cross@nuisance_if.T).T
                if independent is not None:
                    nuisance_if_trial=-(np.linalg.pinv(nuisance_jac,rcond=1e-10)@nuisance_trial.T).T
                    independent-=solve_joint(cross@nuisance_if_trial.T).T
            except np.linalg.LinAlgError as exc:
                raise GateBlockedError('SEQUENTIAL_INFERENCE_UNSTABLE','longitudinal IPCW score Jacobian is singular') from exc
        covmu=(N/(N-1))*influence[:,-2:].T@influence[:,-2:]
        d=np.array([1.,-1.]);se=float(math.sqrt(max(0.,d@covmu@d))); result['clustered_sandwich_se_rd']=se;result['risk_difference_ci95']=[rd-1.95996398454*se,rd+1.95996398454*se]
        if n>1:
            cov_ind=(n/(n-1))*independent[:,-2:].T@independent[:,-2:]
            result['unclustered_person_trial_se_rd']=float(math.sqrt(max(0.,d@cov_ind@d)))
        if mu[0]>0 and mu[1]>0:
            logr=np.array([1/mu[0],-1/mu[1]])
            selog=float(math.sqrt(max(0.,logr@covmu@logr)))
            result['risk_ratio_ci95']=[float(math.exp(math.log(rr)-1.95996398454*selog)),float(math.exp(math.log(rr)+1.95996398454*selog))]
    if tiers:
        by={}
        for row in data: by.setdefault(row['subject_id'],[]).append(row)
        groups={0:[],1:[]}
        for trajectory in by.values():
            ever=int(any(row['treatment']==1 for row in trajectory))
            groups[ever].append(int(any(row['event']==1 for row in trajectory)))
        naive={str(a):float(np.mean(groups[a])) if groups[a] else None for a in (0,1)}
        single_protocol={**protocol,'enrollment_periods':1}
        try:
            single=_estimate(data,single_protocol,inference=inference,tiers=False)
            single_tier={'risk_difference':single['risk_difference'],'risk_difference_ci95':single.get('risk_difference_ci95'),'cif_by_arm':single['cif_by_arm']}
        except GateBlockedError as exc:
            single_tier={'status':'blocked','error_code':exc.code}
        result['comparison_tiers']={
            'tier_1':{'naive_ever_vs_never_primary_event_risk':naive,'single_origin_m0':single_tier},
            'tier_2':{'risk_difference':rd,'unclustered_se_rd':result.get('unclustered_person_trial_se_rd'),'warning':'Repeated entry by one subject makes an independence-based standard error too narrow.'},
            'tier_3':{'risk_difference':rd,'clustered_sandwich_se_rd':result.get('clustered_sandwich_se_rd'),'risk_difference_ci95':result.get('risk_difference_ci95')},
        }
    return result


def _safe_public(value):
    def scan(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k.lower() in BAD_KEYS: raise ContractError('ROW_LEVEL_DATA_PROHIBITED',f'forbidden public key {k}')
                scan(k);scan(x)
        elif isinstance(v,list):
            for x in v:scan(x)
        elif isinstance(v,str) and LEAK.search(v): raise ContractError('ROW_LEVEL_DATA_PROHIBITED','subject identifier in public artifact')
    scan(value);return value


def run_sequential(protocol_path:Path, cohort_path:Path, out:Path):
    out=Path(out)
    if out.exists(): raise ContractError('OUTPUT_EXISTS','destination exists')
    if not out.parent.is_dir(): raise ContractError('OUTPUT_PARENT_MISSING','destination parent does not exist')
    _,protocol=read_strict_json(Path(protocol_path));validate_sequential_protocol(protocol)
    data=read_person_period(cohort_path,protocol)
    try: result=_estimate(data,protocol)
    except GateBlockedError as exc:
        payload=_safe_public({'status':'blocked','error_code':exc.code,'detail':str(exc),**getattr(exc,'diagnostics',{})})
        banner=f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Sequential trial gate blocked</title><main><strong style="background:#B00020;color:#FFFFFF">Analysis blocked: {exc.code}</strong><p>No effect estimate or counterfactual curve was released.</p></main></html>\n'
        _safe_public(banner)
        def _populate_blocked(stage: Path) -> None:
            atomic_write_bytes(stage/'sequential_diagnostics.json',json_bytes(payload))
            atomic_write_text(stage/'sequential_report.html',banner)
        atomic_publish(out,_populate_blocked)
        raise
    result=_safe_public(result)
    def _populate_passed(stage: Path) -> None:
        atomic_write_bytes(stage/'sequential_diagnostics.json',json_bytes({k:v for k,v in result.items() if k not in ('cif_by_arm','risk_difference','risk_ratio','risk_difference_ci95')}))
        atomic_write_bytes(stage/'sequential_estimates.json',json_bytes(result))
        _write_visuals(stage,result)
    atomic_publish(out,_populate_passed)
    return result


def _write_visuals(out:Path, result:dict):
    curves=result['cif_by_arm']; k=len(curves['0']); width=600;height=300
    ymax=max(.001,max(curves['0']+curves['1']))*1.08
    points=[]
    for a,color in (('0','#1F77B4'),('1','#D62728')):
        coords=' '.join(f'{60+j*500/max(1,k-1):.2f},{245-v/ymax*190:.2f}' for j,v in enumerate(curves[a]))
        points.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/>')
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="max-width:100%;height:auto;display:block"><rect width="600" height="300" fill="#FFFFFF"/><path d="M60 40V245H560" stroke="#333333" fill="none"/>{"".join(points)}<text x="60" y="280" fill="#333333">Sequential trial relative follow-up period</text></svg>\n'
    _safe_public(svg)
    atomic_write_text(out/'sequential_cif_comparison.svg',svg)
    ci=result.get('risk_difference_ci95',[])
    badge='<strong style="background:#FFCC66;color:#663300">Surveillance intensity asymmetry</strong>' if result['surveillance_diagnostics']['warning'] else ''
    if result.get('optimizer_converged') is False:
        badge+='<strong style="background:#B00020;color:#FFFFFF">Optimizer convergence warning (optimizer_converged=false): non-converged model fit.</strong>'
    tiers=result['comparison_tiers'];naive=tiers['tier_1']['naive_ever_vs_never_primary_event_risk'];single=tiers['tier_1']['single_origin_m0']
    single_text=f"{single['risk_difference']:.4f}" if 'risk_difference' in single else 'Blocked by small-sample gate'
    body=(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Sequential target trials</title><main>'
          f'<h1>Sequential target trials</h1>{badge}<p>Synthetic data only. Not clinical efficacy evidence.</p>'
          f'<h2>Three-tier comparison</h2><table><tr><th>Tier</th><th>Contrast</th><th>Estimate</th></tr>'
          f'<tr><td>1</td><td>Naive ever-versus-never primary-event risk</td><td>{naive["1"]!s} versus {naive["0"]!s}</td></tr>'
          f'<tr><td>1</td><td>Trial m=0 only adjusted risk difference</td><td>{single_text}</td></tr>'
          f'<tr><td>2</td><td>Unclustered pooled reference</td><td>{result["risk_difference"]:.4f}; SE {result.get("unclustered_person_trial_se_rd")!s}. Repeated subjects can narrow this SE.</td></tr>'
          f'<tr><td>3</td><td>Sequential target trials, subject-clustered</td><td>{result["risk_difference"]:.4f}; 95% CI [{ci[0]:.4f}, {ci[1]:.4f}]</td></tr></table>'
          f'<p>Unique subjects: {result["n_unique_subjects"]}; person trials: {result["n_person_trials"]}.</p>'
          f'<figure aria-label="Cumulative incidence curves">{svg}</figure></main></html>\n')
    _safe_public(body)
    atomic_write_text(out/'sequential_report.html',body)


def subject_block_bootstrap(data:list[dict],protocol:dict,*,replications:int=200,seed:int=42)->dict:
    """Resample complete source trajectories, assigning a fresh private ID to each draw."""
    if type(replications) is not int or replications<2 or replications>5000:
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','bootstrap replications must be 2..5000')
    by={}
    for row in data: by.setdefault(row['subject_id'],[]).append(row)
    ids=sorted(by);rng=np.random.default_rng(seed); estimates=[]
    for b in range(replications):
        check_synthetic_execution_guard()
        sample=[]
        for j,index in enumerate(rng.integers(0,len(ids),len(ids))):
            for row in by[ids[index]]:
                rep_cluster_id=f'SYN-BOOT-{j:06d}'
                sample.append({**row,'subject_id':rep_cluster_id,'rep_cluster_id':rep_cluster_id})
        sample.sort(key=lambda r:(r['subject_id'],r['period']))
        try: estimates.append(_estimate(sample,protocol,inference=False,tiers=False)['risk_difference'])
        except GateBlockedError: continue
    if len(estimates)<max(2,replications*.9):
        raise GateBlockedError('SEQUENTIAL_INFERENCE_UNSTABLE','too many bootstrap replicates failed gates')
    return {'replications_completed':len(estimates),'bootstrap_se_rd':float(np.std(estimates,ddof=1)),'bootstrap_ci95_rd':[float(x) for x in np.quantile(estimates,[.025,.975])]}


def sequential_synthetic_truth_rd(protocol:dict)->float:
    """Gauss-Hermite target-risk contrast for the built-in Gaussian-frailty DGP."""
    if protocol.get('weighting','overlap')!='overlap':
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','analytic synthetic truth currently requires overlap weighting')
    nodes,weights=np.polynomial.hermite.hermgauss(32)
    normal=nodes*math.sqrt(2);mass=np.outer(weights,weights)/math.pi
    x,z=np.meshgrid(normal,normal,indexing='ij')
    frailty_scale=float(protocol.get('dgp_frailty_scale',1.0))
    h0=expit(-4+.18*x+frailty_scale*z);h1=expit(-4+.18*x+frailty_scale*z+float(protocol.get('dgp_treatment_log_odds',0.0)))
    K=protocol['trial_followup_periods'];risk1=1-(1-h1)**K
    eligible=np.ones_like(x);target=np.zeros_like(x);weighted_contrast=np.zeros_like(x)
    for m in range(protocol['enrollment_periods']):
        initiation=expit(-3+.05*m+.3*x)
        mass_m=eligible*initiation*(1-initiation)
        if protocol.get('estimand','itt').lower()=='per_protocol':
            risk0=1-(1-h0)**K
        else:
            untreated=1-h0;treated=np.zeros_like(x)
            for u in range(1,K):
                later_initiation=expit(-3+.05*(m+u)+.3*x)
                treated=(treated+untreated*later_initiation)*(1-h1)
                untreated=untreated*(1-later_initiation)*(1-h0)
            risk0=1-untreated-treated
        weighted_contrast+=mass_m*(risk1-risk0)
        target+=mass_m
        eligible*=(1-initiation)*(1-h0)*(1-.012)
    return float(np.sum(mass*weighted_contrast)/np.sum(mass*target))


def evaluate_sequential_coverage_mc(protocol:dict,*,mc_replications:int=200,seed:int=42,cases:int=500,true_rd:float|None=None,bootstrap_replications:int=50)->dict:
    """Deterministic coverage harness; requires the configured minimum of 200 cohorts."""
    if type(mc_replications) is not int or not 200<=mc_replications<=1000:
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','mc_replications must be in [200,1000]')
    validate_sequential_protocol(protocol)
    if true_rd is None: true_rd=sequential_synthetic_truth_rd(protocol)
    from tempfile import TemporaryDirectory
    hit=0; naive_hit=0; valid=0;bootstrap_check=None
    for rep in range(mc_replications):
        with TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'protocol.json').write_bytes(json_bytes(protocol))
            synth_sequential(p/'protocol.json',seed+rep,cases,p/'cohort.csv')
            data=read_person_period(p/'cohort.csv',protocol)
            try: result=_estimate(data,protocol,tiers=False)
            except GateBlockedError: continue
            if bootstrap_check is None:
                boot=subject_block_bootstrap(data,protocol,replications=bootstrap_replications,seed=seed+10_000)
                bootstrap_check={'sandwich_se_rd':result['clustered_sandwich_se_rd'],'bootstrap_se_rd':boot['bootstrap_se_rd'],'se_ratio':boot['bootstrap_se_rd']/result['clustered_sandwich_se_rd']}
            valid+=1;lo,hi=result['risk_difference_ci95'];hit+=lo<=true_rd<=hi
            naive_se=result['unclustered_person_trial_se_rd'];naive_hit+=abs(result['risk_difference']-true_rd)<=1.95996398454*naive_se
    if valid != mc_replications:
        raise GateBlockedError('SEQUENTIAL_INFERENCE_UNSTABLE',f'{mc_replications-valid} Monte Carlo cohorts failed gates; coverage requires every prespecified replicate')
    rate=hit/valid
    delta=2.58*math.sqrt(.95*.05/mc_replications)
    naive_rate=naive_hit/valid
    return {'replications_requested':mc_replications,'replications_valid':valid,'true_risk_difference':true_rd,'coverage':rate,'naive_person_trial_coverage':naive_rate,'bootstrap_check':bootstrap_check,'tolerance':[.95-delta,.95+delta],'passes':(.95-delta<=rate<=.95+delta and naive_rate<.85 and .7<=bootstrap_check['se_ratio']<=1.3)}


def synth_sequential(protocol_path:Path, seed:int, cases:int, out:Path):
    import csv
    _,protocol=read_strict_json(Path(protocol_path));validate_sequential_protocol(protocol)
    if type(seed) is not int or not 0<=seed<2**32 or type(cases) is not int or not 100<=cases<=20000:
        raise ContractError('INVALID_SEQUENTIAL_PROTOCOL','seed or cases outside supported range')
    rng=np.random.default_rng(seed);out=Path(out)
    if out.exists(): raise ContractError('OUTPUT_EXISTS','destination exists')
    cov=sorted(protocol.get('covariates',{})); headers=['subject_id','period','treatment','event','censored','visit_observed']+cov
    records=[]
    for i in range(cases):
        x=float(rng.normal()); frailty=float(rng.normal()); treated=False; stopped=False
        for t in range(protocol['enrollment_periods']+protocol['trial_followup_periods']-1):
            if stopped: break
            if not treated: treated=bool(rng.random()<expit(-3.0+.05*t+.3*x))
            risk=expit(-4.0+.18*x+float(protocol.get('dgp_frailty_scale',1.0))*frailty+float(protocol.get('dgp_treatment_log_odds',0.0))*treated)
            event=1 if rng.random()<risk else 0
            censored=int(event==0 and rng.random()<.012)
            visit=int(rng.random()<.8)
            rec={'subject_id':f'SYN-{i:06d}','period':t,'treatment':int(treated),'event':event,'censored':censored,'visit_observed':visit}
            rec.update({name:x for name in cov});records.append(rec)
            stopped=bool(event or censored)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=headers);writer.writeheader();writer.writerows(records)
    return {'status':'generated','n_subjects':cases,'n_person_periods':len(records),'cohort_path':str(out)}
