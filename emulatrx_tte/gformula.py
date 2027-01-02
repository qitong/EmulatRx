"""Synthetic-only longitudinal parametric g-formula with fail-closed diagnostics."""
from __future__ import annotations
import csv
import html
import math
from pathlib import Path
import re
import json
from jsonschema import Draft202012Validator
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import minimize
from ._common import (
    ContractError,
    GateBlockedError,
    atomic_publish,
    atomic_write_bytes,
    atomic_write_text,
    check_destination,
    check_synthetic_execution_guard,
    is_gformula_enabled,
    is_strict_number,
    json_bytes,
    read_strict_json,
)
from ._convergence import (
    convergence_trace_scope,
    handle_optimizer_convergence,
    has_binary_complete_separation_lp,
    has_multinomial_complete_separation_lp,
)

LEAK = re.compile(r'(?i)(?<![A-Za-z0-9])(?:SYN|SIM)-[A-Za-z0-9_*-]+')
IDS = frozenset(('synthetic_case_id','subject_id','__subject_id','subject_identifier','patient_id','patient_identifier','deid_patient_id','person_id','record_id','case_no','mrn','id'))
BAD = frozenset(('raw_records','rows','patients','subjects','trajectories','subject_ids'))
FUTURE = re.compile(r'(?i)(?:^|_)(?:lead_|next_|future_)')

def _safe_public(value):
    if isinstance(value,dict):
        for k,v in value.items():
            if str(k).lower() in BAD: raise ContractError('ROW_LEVEL_DATA_PROHIBITED','ROW_LEVEL_DATA_PROHIBITED: forbidden row-level key')
            _safe_public(k); _safe_public(v)
    elif isinstance(value,list):
        for x in value: _safe_public(x)
    elif isinstance(value,str) and LEAK.search(value):
        raise ContractError('ROW_LEVEL_DATA_PROHIBITED','ROW_LEVEL_DATA_PROHIBITED: identifier token in public data')
    return value

def _err(code,detail): raise ContractError(code,f'{code}: {detail}')
def validate_gformula_protocol(p, *, _skip_enabled=False):
    if not _skip_enabled and not is_gformula_enabled(): _err('GFORMULA_DISABLED','module disabled')
    if not isinstance(p,dict): _err('INVALID_GFORMULA_PROTOCOL','object required')
    _safe_public(p)
    if p.get('data_mode')!='synthetic_only': _err('GFORMULA_SYNTHETIC_ONLY','synthetic_only required')
    K=p.get('followup_periods')
    if type(K) is not int or not 2<=K<=24: _err('INVALID_GFORMULA_PROTOCOL','followup_periods must be 2..24')
    p=dict(p);p['followup_periods']=K
    gate=p.get('calibration_gate',{})
    v=gate.get('max_abs_natural_course_cif_residual') if isinstance(gate,dict) else None
    if not is_strict_number(v) or not 0<float(v)<=.15: _err('MISSING_PRESPECIFIED_CALIBRATION_THRESHOLD','explicit finite threshold in (0,0.15] required')
    z=gate.get('max_standardized_cif_z',3.0)
    if not is_strict_number(z) or not 2<=z<=4: _err('INVALID_GFORMULA_PROTOCOL','invalid z threshold')
    for name,lo,hi,default in [('min_regime_followers_per_period',5,50,10),('min_conditional_adherence_prob',.005,.10,.01),('max_extrapolated_trajectory_fraction',0,.10,.05)]:
        x=p.get(name,default)
        if not is_strict_number(x) or not lo<=x<=hi or (name.startswith('min_regime') and type(x) is not int): _err('INVALID_GFORMULA_PROTOCOL',f'invalid {name}')
    dgp_censor=p.get('dgp_censoring_probability',.01)
    if not is_strict_number(dgp_censor) or not 0<=dgp_censor<=.5:_err('INVALID_GFORMULA_PROTOCOL','invalid synthetic censoring probability')
    for name,lo,hi,default in [('mc_size',2000,50000,10000),('bootstrap_iterations',40,500,100),('seed',0,2**32-1,42)]:
        x=p.get(name,default)
        if type(x) is not int or not lo<=x<=hi: _err('INVALID_GFORMULA_PROTOCOL',f'invalid {name}')
    model=p.get('model_specification',{})
    if not isinstance(model,dict) or set(model)-{'omit_time_varying_from_hazard','omit_prior_treatment_from_transition'} or any(type(v) is not bool for v in model.values()): _err('INVALID_GFORMULA_PROTOCOL','invalid model specification')
    cov=p.get('time_varying_covariates',[])
    if not isinstance(cov,list) or not cov: _err('INVALID_GFORMULA_PROTOCOL','time_varying_covariates required')
    for c in cov:
        if not isinstance(c,dict) or not isinstance(c.get('name'),str): _err('INVALID_GFORMULA_PROTOCOL','invalid time-varying covariate')
        if FUTURE.search(c['name']): _err('FUTURE_COVARIATE_PROHIBITED','future time-varying covariate')
        if c.get('kind') not in ('binary','continuous') or type(c.get('lag_order',1)) is not int or c.get('lag_order',1) not in (1,2): _err('INVALID_GFORMULA_PROTOCOL','invalid time-varying covariate kind or lag')
    base=p.get('baseline_covariates',[])
    if not isinstance(base,list): _err('INVALID_GFORMULA_PROTOCOL','baseline_covariates must be a list')
    for c in base:
        if not isinstance(c,dict) or not isinstance(c.get('name'),str): _err('INVALID_GFORMULA_PROTOCOL','invalid baseline covariate')
        if FUTURE.search(c['name']) or not is_strict_number(c.get('assessed_period_offset')) or c['assessed_period_offset']>0: _err('FUTURE_COVARIATE_PROHIBITED','invalid baseline assessment offset')
    outcome=p.get('outcome',{})
    if not isinstance(outcome,dict): _err('INVALID_GFORMULA_PROTOCOL','outcome must be an object')
    codes=outcome.get('competing_event_codes',[])
    if not isinstance(codes,list) or any(type(x) is not int or x<2 for x in codes) or len(set(codes))!=len(codes): _err('INVALID_GFORMULA_PROTOCOL','invalid competing event codes')
    regimes=p.get('interventions')
    if not isinstance(regimes,list) or not 2<=len(regimes)<=4: _err('INVALID_GFORMULA_PROTOCOL','2..4 interventions required')
    names=[]
    for g in regimes:
        if not isinstance(g,dict) or not isinstance(g.get('id'),str) or g.get('type') not in ('always_treat','never_treat','threshold_dynamic'): _err('INVALID_GFORMULA_PROTOCOL','invalid intervention')
        names.append(g['id'])
        if g['type']=='threshold_dynamic':
            if g.get('covariate') not in [c['name'] for c in cov] or g.get('operator') not in ('>=','<=') or not is_strict_number(g.get('threshold')) or type(g.get('sustain_once_initiated',False)) is not bool: _err('INVALID_GFORMULA_PROTOCOL','invalid dynamic threshold')
    if len(set(names))!=len(names) or p.get('reference_regime_id') not in names: _err('INVALID_GFORMULA_PROTOCOL','unique IDs and reference required')
    cov_names=[c['name'] for c in base+cov]
    reserved=IDS|{'period','treatment','event','censored'}
    if any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',name) or name.lower() in reserved for name in cov_names) or len({x.lower() for x in cov_names})!=len(cov_names):
        _err('INVALID_GFORMULA_PROTOCOL','covariate names must be unique identifiers outside reserved columns')
    schema_path=Path(__file__).resolve().parents[1]/'schemas'/'tte-gformula-v1.schema.json'
    schema=json.loads(schema_path.read_text(encoding='utf-8'))
    errors=list(Draft202012Validator(schema).iter_errors(p))
    if errors:_err('INVALID_GFORMULA_PROTOCOL',f'schema violation at {list(errors[0].path)}: {errors[0].message}')
    return p

def read_gformula_cohort(path,p, *, _skip_enabled=False):
    p=validate_gformula_protocol(p,_skip_enabled=_skip_enabled); data=[]
    try:
        with Path(path).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f); fields=reader.fieldnames or []; lower={x.lower():x for x in fields}; ids=[x for x in fields if x.lower() in IDS]
            if not ids: _err('GFORMULA_SYNTHETIC_ONLY','subject ID column required')
            if len(lower)!=len(fields): _err('INVALID_GFORMULA_COHORT','duplicate case-insensitive column')
            if any(FUTURE.search(x) for x in fields): _err('FUTURE_COVARIATE_PROHIBITED','future column')
            required={'period','treatment','event','censored',*[c['name'].lower() for c in p['time_varying_covariates']],*[c['name'].lower() for c in p.get('baseline_covariates',[])]}
            if not required.issubset(lower): _err('INVALID_GFORMULA_COHORT','missing required columns')
            for row in reader:
                if None in row or any(v is None for v in row.values()): _err('INVALID_GFORMULA_COHORT','ragged CSV row')
                if any(not re.fullmatch(r'SYN-[A-Za-z0-9_-]+',str(row[x] or '')) for x in ids): _err('GFORMULA_SYNTHETIC_ONLY','non SYN ID')
                if len({row[x] for x in ids})!=1: _err('INVALID_GFORMULA_COHORT','conflicting subject ID aliases')
                for key,val in row.items():
                    if key and key.lower().endswith(('__assessed_period_offset','__assessed_day_offset')):
                        try: n=float(val)
                        except (TypeError,ValueError): n=math.nan
                        if not math.isfinite(n) or n>0: _err('FUTURE_COVARIATE_PROHIBITED','invalid sidecar offset')
                try:
                    r={'subject_id':row[ids[0]]}
                    for key in ('period','treatment','event','censored'):
                        raw=row[lower[key]]
                        if not re.fullmatch(r'[0-9]+',str(raw)): raise ValueError(key)
                        r[key]=int(raw)
                    for c in p['time_varying_covariates']+p.get('baseline_covariates',[]): r[c['name']]=float(row[lower[c['name'].lower()]])
                except (ValueError,KeyError,TypeError) as exc: raise ContractError('INVALID_GFORMULA_COHORT','INVALID_GFORMULA_COHORT: invalid cell') from exc
                if r['period']>=p['followup_periods'] or r['treatment'] not in (0,1) or r['censored'] not in (0,1) or r['event'] not in {0,1,*p.get('outcome',{}).get('competing_event_codes',[])} or (r['event'] and r['censored']) or any(not math.isfinite(r[c['name']]) or (c.get('kind')=='binary' and r[c['name']] not in (0,1)) for c in p['time_varying_covariates']+p.get('baseline_covariates',[])): _err('INVALID_GFORMULA_COHORT','invalid row')
                data.append(r)
    except (OSError,UnicodeError,csv.Error) as exc: raise ContractError('INVALID_GFORMULA_COHORT',f'INVALID_GFORMULA_COHORT: {exc}') from exc
    data.sort(key=lambda r:(r['subject_id'],r['period']))
    if not data: _err('INVALID_GFORMULA_COHORT','empty cohort')
    last={}; terminal=set();baseline={}
    for r in data:
        sid=r['subject_id'];k=r['period']
        if k!=last.get(sid,-1)+1 or sid in terminal: _err('INVALID_GFORMULA_COHORT','period gap, duplicate or post-terminal row')
        if sid in last and any(r[c['name']]!=baseline[sid][c['name']] for c in p.get('baseline_covariates',[])):
            _err('INVALID_GFORMULA_COHORT','baseline covariate must be time-invariant within subject')
        baseline.setdefault(sid,r)
        last[sid]=k
        if r['event'] or r['censored']: terminal.add(sid)
    return data

def _period_terms(k,p):
    return [float(k==j) for j in range(1,p['followup_periods'])]

def _features(r,history,p,*,include_current=True,include_biomarkers=True):
    k=r['period'];x=[1.,*_period_terms(k,p)]
    x += [r[c['name']] for c in p.get('baseline_covariates',[])]
    if include_biomarkers:
        x += [r[c['name']] for c in p['time_varying_covariates']]
        x += [history[-1][c['name']] if k>=1 else 0. for c in p['time_varying_covariates']]
        x += [history[-2][c['name']] if k>=2 else 0. for c in p['time_varying_covariates'] if c.get('lag_order',1)==2]
    previous=history[-1]['treatment'] if k>=1 else 0.
    cumulative=sum(h['treatment'] for h in history)
    x += [previous,cumulative]
    if include_current:
        x += [r['treatment'],cumulative+r['treatment']]
    return x

def _outcome_features(r,history,p):
    return _features(r,history,p,include_biomarkers=not p.get('model_specification',{}).get('omit_time_varying_from_hazard',False))

def _transition_features(cur,history,p,cov_index):
    k=cur['period'];prev=history[-1]
    x=[1.,*_period_terms(k,p)]
    x += [cur[c['name']] for c in p.get('baseline_covariates',[])]
    x += [cur[c['name']] for c in p['time_varying_covariates'][:cov_index]]
    x += [prev[c['name']] for c in p['time_varying_covariates']]
    x += [history[-2][c['name']] if k>=2 else 0. for c in p['time_varying_covariates'] if c.get('lag_order',1)==2]
    prior=0. if p.get('model_specification',{}).get('omit_prior_treatment_from_transition') else prev['treatment']
    x += [prior,sum(h['treatment'] for h in history)]
    return x

def _gformula_binary_complete_separation(z, y):
    """Scale-invariant Albert & Anderson (1984) strict linear separation certificate."""
    if z.size == 0 or not np.all(np.isfinite(z)):
        return False
    if not np.all((y == 0.0) | (y == 1.0)):
        return False
    n0 = int(np.sum(y == 0.0)); n1 = int(np.sum(y == 1.0))
    if n0 < 1 or n1 < 1:
        return False
    return bool(np.all(((2.0 * y - 1.0) * z) > 0.0))

def _gformula_multinomial_complete_separation(eta, y, codes):
    """Scale-invariant Albert & Anderson (1984) strict multinomial separation certificate."""
    if eta.size == 0 or not np.all(np.isfinite(eta)):
        return False
    all_codes = [0, *codes]
    counts = [int(np.sum(y == c)) for c in all_codes]
    if sum(1 for c in counts if c >= 1) < 2:
        return False
    code_to_col = {c: idx for idx, c in enumerate(all_codes)}
    cols = np.array([code_to_col[int(v)] for v in y], dtype=int)
    assigned = eta[np.arange(len(y)), cols]
    mask = np.zeros_like(eta, dtype=bool)
    mask[np.arange(len(y)), cols] = True
    max_other = np.max(np.where(mask, -np.inf, eta), axis=1)
    return bool(np.all(assigned > max_other))

def _fit(X,y,kind,*,maxiter=None):
    X=np.asarray(X,float);y=np.asarray(y,float)
    width = X.shape[1] if X.ndim == 2 else 0
    if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y) or len(X)==0 or not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        handle_optimizer_convergence(
            estimator=f'gformula.{kind}_glm',
            method='lstsq' if kind=='continuous' else 'L-BFGS-B',
            converged=False,nit=0,grad_norm=float('nan'),param_norm=0.0,
            optimizer_status=3,optimizer_message='Non-finite or invalid design matrix / response in g-formula fit',
        )
        return np.zeros(max(width,1),float),0.
    if kind=='continuous':
        b=np.linalg.lstsq(X,y,rcond=None)[0]
        rank=np.linalg.matrix_rank(X)
        sigma=float(np.sqrt(np.sum((y-X@b)**2)/max(len(y)-rank,1)))
        finite_ok=bool(np.all(np.isfinite(b)) and math.isfinite(sigma))
        handle_optimizer_convergence(
            estimator='gformula.continuous_glm',method='lstsq',
            converged=finite_ok,nit=1,grad_norm=0.0 if finite_ok else float('nan'),
            param_norm=float(np.max(np.abs(b))) if np.all(np.isfinite(b)) else float('nan'),
            optimizer_status=0 if finite_ok else 3,
            optimizer_message='Linear least squares solved' if finite_ok else 'Non-finite least-squares estimate',
        )
        if not finite_ok:
            b=np.nan_to_num(b,nan=0.0,posinf=0.0,neginf=0.0)
            sigma=0.0
        return b,sigma
    def fun(b):
        z=X@b;p=expit(z);ridge=1e-6*np.dot(b[1:],b[1:])
        if np.all(np.isfinite(z)) and float(np.max(np.abs(z)))<=500.0:
            loss=np.logaddexp(0,z).sum()-y@z+ridge
        else:
            nll_terms=np.where(z>=0.0,np.logaddexp(0.0,-z)+(1.0-y)*z,np.logaddexp(0.0,z)-y*z)
            loss=float(nll_terms.sum())+ridge
        grad=X.T@(p-y);grad[1:]+=2e-6*b[1:]
        return float(loss),grad
    opts={'maxiter':int(maxiter)} if maxiter is not None else None
    fit=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options=opts)
    beta=np.asarray(fit.x,float)
    nit=int(getattr(fit,'nit',0))
    status=int(getattr(fit,'status',0 if fit.success else 2))
    message=str(getattr(fit,'message',''))
    fit_jac=getattr(fit,'jac',None)
    jac_finite=True if fit_jac is None else bool(np.all(np.isfinite(np.asarray(fit_jac,float))))
    if np.all(np.isfinite(beta)):
        loss_val,grad_val=fun(beta)
        z_final=X@beta
    else:
        loss_val=float('nan');grad_val=np.full_like(beta,np.nan);z_final=np.full(len(X),np.nan)
    finite_all=bool(np.all(np.isfinite(beta)) and jac_finite and math.isfinite(loss_val) and np.all(np.isfinite(grad_val)) and np.all(np.isfinite(z_final)))
    grad_norm=float(np.max(np.abs(grad_val))) if np.all(np.isfinite(grad_val)) else float('nan')
    param_norm=float(np.max(np.abs(beta))) if np.all(np.isfinite(beta)) else float('nan')
    separated=bool(
        finite_all
        and (
            _gformula_binary_complete_separation(z_final,y)
            or has_binary_complete_separation_lp(X,y,probs=expit(z_final))
        )
    )
    converged=bool(fit.success and finite_all and not separated)
    if not finite_all:
        status=3;message='Non-finite parameters, objective, or gradient in g-formula binary GLM'
    elif separated:
        status=4;message='Complete linear separation detected in g-formula binary GLM'
    handle_optimizer_convergence(
        estimator='gformula.binary_glm',method='L-BFGS-B',
        converged=converged,nit=nit,grad_norm=grad_norm,param_norm=param_norm,
        optimizer_status=status,optimizer_message=message,
    )
    if not np.all(np.isfinite(beta)):
        beta=np.nan_to_num(beta,nan=0.0,posinf=35.0,neginf=-35.0)
    return beta,0.

def _multinomial_fit(X,y,codes,*,maxiter=500):
    from scipy.special import logsumexp
    X=np.asarray(X,float);y=np.asarray(y,int);q=len(codes);width=X.shape[1] if X.ndim==2 else 0
    if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y) or len(X)==0 or not np.all(np.isfinite(X)):
        handle_optimizer_convergence(
            estimator='gformula.multinomial_hazard_glm',method='L-BFGS-B',
            converged=False,nit=0,grad_norm=float('nan'),param_norm=0.0,
            optimizer_status=3,optimizer_message='Non-finite or invalid design matrix in g-formula multinomial fit',
        )
        return {code:np.zeros(max(width,1),float) for code in codes}
    targets=np.column_stack([y==code for code in codes]).astype(float)
    def fun(flat):
        beta=flat.reshape(q,width);eta=np.column_stack([np.zeros(len(X)),X@beta.T]);lse=logsumexp(eta,axis=1)
        probs=np.exp(eta-lse[:,None])[:,1:]
        loss=lse.sum()-np.sum(targets*(X@beta.T))+1e-6*np.sum(beta[:,1:]**2)
        grad=(probs-targets).T@X;grad[:,1:]+=2e-6*beta[:,1:]
        return float(loss),grad.ravel()
    fitted=minimize(fun,np.zeros(q*width),jac=True,method='L-BFGS-B',options={'maxiter':int(maxiter)})
    flat_x=np.asarray(fitted.x,float)
    nit=int(getattr(fitted,'nit',0))
    status=int(getattr(fitted,'status',0 if fitted.success else 2))
    message=str(getattr(fitted,'message',''))
    fit_jac=getattr(fitted,'jac',None)
    jac_finite=True if fit_jac is None else bool(np.all(np.isfinite(np.asarray(fit_jac,float))))
    if np.all(np.isfinite(flat_x)):
        loss_val,grad_val=fun(flat_x)
        beta=flat_x.reshape(q,width)
        eta_final=np.column_stack([np.zeros(len(X)),X@beta.T])
    else:
        loss_val=float('nan');grad_val=np.full_like(flat_x,np.nan);beta=np.full((q,width),np.nan);eta_final=np.full((len(X),q+1),np.nan)
    finite_all=bool(np.all(np.isfinite(flat_x)) and jac_finite and math.isfinite(loss_val) and np.all(np.isfinite(grad_val)) and np.all(np.isfinite(eta_final)))
    grad_norm=float(np.max(np.abs(grad_val))) if np.all(np.isfinite(grad_val)) else float('nan')
    param_norm=float(np.max(np.abs(flat_x))) if np.all(np.isfinite(flat_x)) else float('nan')
    probs_final=np.exp(eta_final-logsumexp(eta_final,axis=1,keepdims=True)) if finite_all else None
    separated=bool(
        finite_all
        and (
            _gformula_multinomial_complete_separation(eta_final,y,codes)
            or has_multinomial_complete_separation_lp(X,y,[0,*codes],probs=probs_final)
        )
    )
    converged=bool(fitted.success and finite_all and not separated)
    if not finite_all:
        status=3;message='Non-finite parameters, objective, or gradient in g-formula multinomial GLM'
    elif separated:
        status=4;message='Complete linear separation detected in g-formula multinomial GLM'
    handle_optimizer_convergence(
        estimator='gformula.multinomial_hazard_glm',method='L-BFGS-B',
        converged=converged,nit=nit,grad_norm=grad_norm,param_norm=param_norm,
        optimizer_status=status,optimizer_message=message,
    )
    if not np.all(np.isfinite(beta)):
        beta=np.nan_to_num(beta,nan=0.0,posinf=35.0,neginf=-35.0)
    return {code:beta[j] for j,code in enumerate(codes)}

def _model(data,p):
    by={}
    for r in data:by.setdefault(r['subject_id'],[]).append(r)
    transition={}
    for m,c in enumerate(p['time_varying_covariates']):
        X=[];y=[]
        for traj in by.values():
            for k in range(1,len(traj)):
                X.append(_transition_features(traj[k],traj[:k],p,m));y.append(traj[k][c['name']])
        if not X:_err('INVALID_GFORMULA_COHORT','insufficient longitudinal transitions')
        transition[c['name']]=_fit(X,y,c['kind'])
    X=[];A=[];H=[];Y=[]
    for traj in by.values():
        for k,r in enumerate(traj):
            hist=traj[:k];X.append(_features(r,hist,p,include_current=False));A.append(r['treatment'])
            if not r['censored']:
                H.append(_outcome_features(r,hist,p));Y.append(r['event'])
    propensity=_fit(X,A,'binary')[0]
    codes=[1]+p.get('outcome',{}).get('competing_event_codes',[])
    if not H:_err('INVALID_GFORMULA_COHORT','no uncensored outcome rows')
    hazards={1:_fit(H,[int(y==1) for y in Y],'binary')[0]} if len(codes)==1 else _multinomial_fit(H,Y,codes)
    return transition,propensity,hazards

def _regime(g,r,previous):
    typ=g['type']
    if typ=='always_treat': return 1
    if typ=='never_treat': return 0
    val=r[g['covariate']];hit=val>=g['threshold'] if g['operator']=='>=' else val<=g['threshold']
    return int(hit or (g.get('sustain_once_initiated',False) and previous))

def _observed_adherence_probability(data,p,prop,g):
    by={}
    for r in data:by.setdefault(r['subject_id'],[]).append(r)
    probabilities=[]
    for traj in by.values():
        for k,r in enumerate(traj):
            if k and any(traj[j]['treatment']!=_regime(g,traj[j],traj[j-1]['treatment'] if j else 0) for j in range(k)):break
            action=_regime(g,r,traj[k-1]['treatment'] if k else 0)
            probability=float(expit(np.dot(_features(r,traj[:k],p,include_current=False),prop)))
            probabilities.append(probability if action else 1-probability)
    return float(np.quantile(probabilities,.005)) if probabilities else 0.

def _simulate(data,p,models,g,seed):
    trans,prop,haz=models;K=p['followup_periods'];M=p.get('mc_size',10000);rng=np.random.default_rng(seed)
    baseline=[r for r in data if r['period']==0];chosen=rng.integers(0,len(baseline),M);cur=[dict(baseline[i]) for i in chosen];history=[[] for _ in range(M)]
    S=np.ones(M);C=np.zeros(M);curve=[];min_prob=1. if g is None else _observed_adherence_probability(data,p,prop,g);extrap=np.zeros(M,bool)
    bounds={}
    for k in range(1,K):
        for c in p['time_varying_covariates']:
            if c['kind']=='continuous':
                vals=[r[c['name']] for r in data if r['period']==k]
                if vals: bounds[k,c['name']]=np.quantile(vals,[.005,.995])
    for k in range(K):
        if k:
            for j,r in enumerate(cur):
                r['period']=k
                for m,c in enumerate(p['time_varying_covariates']):
                    b,sigma=trans[c['name']]
                    x=_transition_features(r,history[j],p,m)
                    value=float(np.dot(x,b))
                    r[c['name']]=float(rng.normal(value,sigma)) if c['kind']=='continuous' else int(rng.random()<expit(value))
                    if (k,c['name']) in bounds:
                        lo,hi=bounds[k,c['name']];extrap[j]|=r[c['name']]<lo or r[c['name']]>hi
        for j,r in enumerate(cur):
            r['period']=k;prob=float(expit(np.dot(_features(r,history[j],p,include_current=False),prop)))
            u=rng.random();a=int(u<prob) if g is None else _regime(g,r,history[j][-1]['treatment'] if history[j] else 0)
            r['treatment']=a
            x=_outcome_features(r,history[j],p)
            h=np.array([expit(np.dot(x,next(iter(haz.values()))))]) if len(haz)==1 else softmax(np.array([0.,*(np.dot(x,b) for b in haz.values())]))[1:]
            if h.sum()>=1.:h=h*(1.-1e-12)/h.sum()
            C[j]+=S[j]*h[0];S[j]*=1-h.sum();history[j].append(dict(r))
        curve.append(float(C.mean()))
    return curve,min_prob,float(np.dot(extrap.astype(float),S)/max(S.sum(),1e-12))

def _observed(data,p):
    """Two-stage IPCW Aalen-Johansen CIF and subject influence-function SE."""
    K=p['followup_periods'];by={}
    for r in data:by.setdefault(r['subject_id'],[]).append(r)
    ids=list(by);n0=len(ids);index={sid:i for i,sid in enumerate(ids)}
    rows_by_period=[[r for r in data if r['period']==k] for k in range(K)]
    within={};continuation={}
    for k,rows in enumerate(rows_by_period):
        if not rows:continue
        X=[_outcome_features(r,by[r['subject_id']][:k],p) for r in rows]
        y=[1-r['censored'] for r in rows]
        within[k]=None if all(y) else _fit(X,y,'binary')[0]
        if k<K-1:
            survivors=[r for r in rows if r['censored']==0 and r['event']==0]
            outcomes=[int(len(by[r['subject_id']])>k+1) for r in survivors]
            if survivors:continuation[k]=None if all(outcomes) else _fit([_outcome_features(r,by[r['subject_id']][:k],p) for r in survivors],outcomes,'binary')[0]
    enter=np.ones(n0);S=1.;cif=0.;psi_s=np.zeros(n0);psi_cif=np.zeros(n0);curve=[];ses=[]
    codes=[1]+p.get('outcome',{}).get('competing_event_codes',[])
    for k,rows in enumerate(rows_by_period):
        if not rows:
            curve.append(cif);ses.append(float(np.sqrt(np.sum(psi_cif**2))/n0));continue
        uncensored=[];weights=[]
        for r in rows:
            if r['censored']:continue
            i=index[r['subject_id']];x=_outcome_features(r,by[r['subject_id']][:k],p)
            pi=1. if within.get(k) is None else float(expit(np.dot(x,within[k])))
            w=enter[i]/max(pi,.01)
            uncensored.append(r);weights.append(w)
        if not weights:
            curve.append(cif);ses.append(float(np.sqrt(np.sum(psi_cif**2))/n0));continue
        denominator=sum(weights);hazards=[];influences=[]
        for code in codes:
            h=sum(w*(r['event']==code) for r,w in zip(uncensored,weights))/denominator
            influence=np.zeros(n0)
            for r,w in zip(uncensored,weights):
                influence[index[r['subject_id']]]+=n0*w*((r['event']==code)-h)/denominator
            hazards.append(h);influences.append(influence)
        old_s=S;old_psi_s=psi_s.copy();h1=hazards[0]
        cif+=old_s*h1;psi_cif+=h1*old_psi_s+old_s*influences[0]
        S=old_s*(1-sum(hazards));psi_s=(1-sum(hazards))*old_psi_s-old_s*sum(influences)
        curve.append(float(cif));ses.append(float(np.sqrt(np.sum(psi_cif**2))/n0))
        if k<K-1:
            for r,w in zip(uncensored,weights):
                if r['event']!=0 or len(by[r['subject_id']])<=k+1:continue
                x=_outcome_features(r,by[r['subject_id']][:k],p)
                pi=1. if continuation.get(k) is None else float(expit(np.dot(x,continuation[k])))
                enter[index[r['subject_id']]]=w/max(pi,.01)
    return curve,ses

def _followers(data,p,g):
    by={}
    for r in data:by.setdefault(r['subject_id'],[]).append(r)
    counts=[]
    for k in range(p['followup_periods']):
        n=0
        for traj in by.values():
            if len(traj)<=k:continue
            if all(traj[j]['treatment']==_regime(g,traj[j],traj[j-1]['treatment'] if j else 0) for j in range(k+1)): n+=1
        counts.append(n)
    return counts

SMALL_CELL = 'suppressed_small_cell'

def _period_diagnostics(data,p):
    cells=[{'period':k,'treatment':a,'count':sum(r['period']==k and r['treatment']==a for r in data)} for k in range(p['followup_periods']) for a in (0,1)]
    hidden_periods={c['period'] for c in cells if c['count']<5}
    if hidden_periods:
        for cell in cells:
            if cell['period'] in hidden_periods:cell['count']=SMALL_CELL
    return {'period_treatment_cells':cells,
            'n_unique_subjects':SMALL_CELL if hidden_periods else sum(r['period']==0 for r in data),
            'n_period_rows':SMALL_CELL if hidden_periods else len(data)}

def _needs_suppression(data,p):
    if _period_diagnostics(data,p)['n_unique_subjects']==SMALL_CELL:return True
    return any(any(x<5 for x in _followers(data,p,g)) for g in p['interventions'])

def _suppress_counts(value):
    if isinstance(value,dict):
        return {k:([SMALL_CELL]*len(v) if k=='followers_per_period' and isinstance(v,list) else _suppress_counts(v)) for k,v in value.items()}
    if isinstance(value,list):return [_suppress_counts(v) for v in value]
    return value

def _clinical_tiers(data,p):
    base=[c['name'] for c in p.get('baseline_covariates',[])];tv=[c['name'] for c in p['time_varying_covariates']];K=p['followup_periods'];result={}
    for name,adjust in [('tier_1_naive_baseline',base),('tier_2_conventional_time_varying',base+tv)]:
        X=np.array([[1.,r['period']/K,r['treatment']]+[r[k] for k in adjust] for r in data]);y=np.array([int(r['event']==1) for r in data]);b=_fit(X,y,'binary')[0]
        risk=[]
        for a in (0,1):
            XX=X.copy();XX[:,2]=a;h=float(expit(XX@b).mean());risk.append(1-(1-h)**K)
        result[name]={'always_treat_risk':risk[1],'never_treat_risk':risk[0],'risk_difference':risk[1]-risk[0]}
    result['tier_2_conventional_time_varying']['bias_mechanism']='Adjusting post-treatment biomarkers can block mediated effects and induce collider stratification; this is an associational teaching contrast.'
    return result

def _dynamic_zero_support(data,p,g):
    if g['type']!='threshold_dynamic':return False
    for k in range(p['followup_periods']):
        at_risk=[r for r in data if r['period']==k]
        for branch in (False,True):
            stratum=[r for r in at_risk if ((r[g['covariate']]>=g['threshold']) if g['operator']=='>=' else (r[g['covariate']]<=g['threshold']))==branch]
            if stratum and not any(r['treatment']==int(branch) for r in stratum):return True
    return False

def analyze_gformula(data,p,*,bootstrap=True,_skip_enabled=False):
    p=validate_gformula_protocol(p,_skip_enabled=_skip_enabled)
    with convergence_trace_scope() as conv_trace:
        models=_model(data,p);obs,se=_observed(data,p);nc,_,_= _simulate(data,p,models,None,p.get('seed',42));threshold=p['calibration_gate']['max_abs_natural_course_cif_residual'];zlim=p['calibration_gate'].get('max_standardized_cif_z',3.)
        diagnostics=[{'time':i+1,'observed_cif':obs[i],'predicted_cif':nc[i],'absolute_residual':abs(obs[i]-nc[i]),'standardized_residual':abs(obs[i]-nc[i])/max(se[i],1e-12)} for i in range(len(nc))]
        suppressed=_needs_suppression(data,p)
        period_diag=_period_diagnostics(data,p)
        if suppressed:period_diag['n_unique_subjects']=SMALL_CELL;period_diag['n_period_rows']=SMALL_CELL
        out={'status':'passed','gate_status':'passed','natural_course':diagnostics,'period_diagnostics':period_diag,'primary_time':p['followup_periods'],'estimates':None}
        def _attach_convergence(payload):
            if conv_trace.has_failures:
                payload['optimizer_converged']=False
                payload['optimizer_convergence_warnings']=conv_trace.failures
            return payload
        if any(d['absolute_residual']>threshold or d['standardized_residual']>zlim for d in diagnostics):
            out.update(status='blocked',gate_status='blocked',error_code='NATURAL_COURSE_MISCALIBRATION_BLOCKED');return _attach_convergence(out)
        regimes={}
        for g in p['interventions']:
            check_synthetic_execution_guard()
            curve,minimum,extrap=_simulate(data,p,models,g,p.get('seed',42));followers=_followers(data,p,g)
            regimes[g['id']]={'cif_curve':curve,'risk':curve[-1],'followers_per_period':followers,'minimum_adherence_probability':minimum,'extrapolated_trajectory_fraction':extrap}
            if min(followers)<p.get('min_regime_followers_per_period',10) or _dynamic_zero_support(data,p,g) or minimum<p.get('min_conditional_adherence_prob',.01) or extrap>p.get('max_extrapolated_trajectory_fraction',.05):
                out.update(status='blocked',gate_status='blocked',error_code='DYNAMIC_POSITIVITY_OR_EXTRAPOLATION_BLOCKED',support_diagnostics={name:{k:v for k,v in item.items() if k not in ('cif_curve','risk')} for name,item in regimes.items()});return _attach_convergence(_suppress_counts(out) if suppressed else out)
        ref=regimes[p['reference_regime_id']]['risk']
        for item in regimes.values():item['risk_difference']=item['risk']-ref;item['risk_ratio']=item['risk']/ref if ref else None
        if bootstrap:
            by={}
            for r in data: by.setdefault(r['subject_id'],[]).append(r)
            clusters=list(by.values());rng=np.random.default_rng(p.get('seed',42)+501)
            draws={name:[] for name in regimes}
            for b in range(p.get('bootstrap_iterations',100)):
                check_synthetic_execution_guard()
                sample=[dict(row,subject_id=f'SYN-BOOT-{j:06d}') for j,ix in enumerate(rng.integers(0,len(clusters),len(clusters))) for row in clusters[int(ix)]]
                fitted=_model(sample,p)
                curves={g['id']:_simulate(sample,p,fitted,g,p.get('seed',42)+10000+b)[0] for g in p['interventions']}
                baseline=curves[p['reference_regime_id']][-1]
                for name,curve in curves.items():draws[name].append((curve[-1],curve[-1]-baseline,curve[-1]/baseline if baseline else float('nan')))
            for name,item in regimes.items():
                arr=np.asarray(draws[name]);item['bootstrap_95_ci']={key:[float(np.quantile(arr[:,j],.025)),float(np.quantile(arr[:,j],.975))] for j,key in enumerate(('risk','risk_difference','risk_ratio')) if np.all(np.isfinite(arr[:,j]))}
        out['estimates']=regimes
        out['comparison_tiers']={**_clinical_tiers(data,p),'tier_3_parametric_gformula':regimes}
        out['limitations']='Synthetic teaching simulation only; model specification and g-null paradox limit interpretation. Not clinical prescribing evidence.'
        return _safe_public(_attach_convergence(_suppress_counts(out) if suppressed else out))

def _render_gformula_report(result,svg=None):
    blocked=result['gate_status']=='blocked'
    css='body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;color:#18334a;line-height:1.5}table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #d5e1e8;padding:.55rem;text-align:left}th{background:#eef5f7}.red{background:#fee2e2;color:#991b1b;padding:1rem}.green{background:#dcfce7;color:#166534;padding:1rem}.note{background:#f1f5f9;padding:1rem}section{margin:1.5rem 0}svg{max-width:100%}'
    tag='red' if blocked else 'green'
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>参数化 g-formula 合成纵向推演</title><style>',css,'</style><main><h1>参数化 g-formula 合成纵向推演</h1><p class="note">仅用于完全合成数据方法学教学；参数模型设定与 g-null 悖论限制解释，不构成真实临床疗效证据或处方依据。</p>',f'<p class="{tag}">{"双门禁阻断：不输出反事实策略估计" if blocked else "自然病程校准与动态支撑门禁通过"}</p>']
    if result.get('optimizer_converged') is False:
        parts.append('<p class="red">优化器收敛告警（optimizer_converged=false）：底层参数模型未通过严格数值收敛校验，严禁视作有效收敛估计。</p>')
    parts.append('<section><h2>门禁 1 · 自然病程全期校准</h2><table><thead><tr><th>期末 t</th><th>观测 CIF</th><th>推演 CIF</th><th>绝对残差</th><th>标准化残差</th></tr></thead><tbody>')
    for row in result['natural_course']:
        parts.append('<tr>'+''.join(f'<td>{html.escape(str(row[key]))}</td>' for key in ('time','observed_cif','predicted_cif','absolute_residual','standardized_residual'))+'</tr>')
    parts.append('</tbody></table></section><section><h2>门禁 2 · 动态正值性与外推</h2><table><thead><tr><th>策略</th><th>逐期遵循人数</th><th>条件遵循概率</th><th>生存加权外推比例</th></tr></thead><tbody>')
    support=result.get('support_diagnostics') or result.get('estimates') or {}
    for name,row in support.items():
        parts.append('<tr><td>'+html.escape(str(name))+'</td>'+''.join('<td>'+html.escape(str(row.get(key)))+'</td>' for key in ('followers_per_period','minimum_adherence_probability','extrapolated_trajectory_fraction'))+'</tr>')
    if not support:parts.append('<tr><td colspan="4">自然病程门禁先行阻断，未发布策略支撑诊断。</td></tr>')
    parts.append('</tbody></table></section>')
    if not blocked:
        tiers=result['comparison_tiers'];parts.append('<section><h2>临床三阶对比</h2><table><thead><tr><th>层级</th><th>持续给药风险</th><th>从不给药风险</th><th>风险差</th></tr></thead><tbody>')
        for key,label in (('tier_1_naive_baseline','第一阶 · 朴素基线调整'),('tier_2_conventional_time_varying','第二阶 · 传统时变回归')):
            row=tiers[key];parts.append('<tr><td>'+label+'</td>'+''.join(f'<td>{row[v]:.6f}</td>' for v in ('always_treat_risk','never_treat_risk','risk_difference'))+'</tr>')
        parts.append('</tbody></table><h3>第三阶 · 参数化 g-formula 策略边际风险</h3><table><thead><tr><th>策略</th><th>末期 CIF</th><th>风险差</th><th>风险比</th><th>95% Bootstrap CI (RD)</th></tr></thead><tbody>')
        for name,row in result['estimates'].items():
            ci=row.get('bootstrap_95_ci',{}).get('risk_difference');parts.append('<tr><td>'+html.escape(name)+'</td>'+''.join(f'<td>{row[key]:.6f}</td>' for key in ('risk','risk_difference','risk_ratio'))+'<td>'+html.escape(str(ci))+'</td></tr>')
        parts.append('</tbody></table>')
        if svg:parts.append('<figure>'+svg+'<figcaption>各策略 1..K 期累计发生率</figcaption></figure>')
        parts.append('</section>')
    parts.append('</main></html>')
    return _safe_public(''.join(parts))

def run_gformula(protocol_path,cohort_path,out):
    _,p=read_strict_json(Path(protocol_path));p=validate_gformula_protocol(p);check_destination(Path(out));data=read_gformula_cohort(Path(cohort_path),p)
    try:
        result=analyze_gformula(data,p)
    except GateBlockedError as exc:
        suppressed=_needs_suppression(data,p)
        period_diag=_period_diagnostics(data,p)
        if suppressed:period_diag['n_unique_subjects']=SMALL_CELL;period_diag['n_period_rows']=SMALL_CELL
        diag_payload={'status':'blocked','gate_status':'blocked','error_code':exc.code,'detail':str(exc),'natural_course':[],'period_diagnostics':period_diag,'primary_time':p['followup_periods'],'estimates':None,'optimizer_converged':False}
        if isinstance(getattr(exc,'diagnostics',None),dict):diag_payload.update(exc.diagnostics)
        blocked_report=_render_gformula_report(diag_payload,None)
        def _populate_blocked(stage: Path) -> None:
            atomic_write_bytes(stage/'gformula_natural_course.json',json_bytes(_safe_public(diag_payload)))
            atomic_write_text(stage/'gformula_report.html',blocked_report)
        atomic_publish(Path(out),_populate_blocked)
        raise
    svg=None
    if result['estimates'] is not None:
        paths=[]
        palette=['#167d9d','#d66a39','#7265a7','#34835d']
        for i,(name,item) in enumerate(result['estimates'].items()):
            vals=item['cif_curve'];denom=max(1,len(vals)-1)
            coords=' '.join(f'{40.0+320.0*j/denom:.3f},{180.0-140.0*v:.3f}' for j,v in enumerate(vals))
            paths.append(f'<polyline fill="none" stroke="{palette[i%len(palette)]}" stroke-width="2" points="{coords}"/>')
        svg=_safe_public('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200" width="100%" style="max-width:100%;height:auto;display:block">'+''.join(paths)+'</svg>')
    report=_render_gformula_report(result,svg if result['estimates'] is not None else None)
    def _populate(stage: Path) -> None:
        atomic_write_bytes(stage/'gformula_natural_course.json',json_bytes(_safe_public({k:v for k,v in result.items() if k not in ('estimates','comparison_tiers')})))
        if result['estimates'] is not None:
            atomic_write_bytes(stage/'gformula_estimates.json',json_bytes(_safe_public({**result['estimates'],'comparison_tiers':result.get('comparison_tiers')})))
            atomic_write_text(stage/'gformula_cif_curves.svg',svg)
        atomic_write_text(stage/'gformula_report.html',report)
    atomic_publish(Path(out),_populate)
    if result['gate_status']=='blocked':
        code=result['error_code'];raise GateBlockedError(code,f'{code}: statistical gate blocked')
    return result,0

def _dgp_hazards(marker,a,lag1,lag2,has_comp):
    eta1=-3+.9*marker-.55*a+.2*lag1+.1*lag2
    if not has_comp:return expit(eta1),None
    probs=softmax(np.stack([np.zeros_like(eta1),eta1,-4+.2*marker],axis=0),axis=0)
    return probs[1],probs[2]

def generate_synthetic_gformula_cohort(protocol_path:Path,seed:int,cases:int,out:Path, *, _skip_enabled=False):
    """Generate deterministic longitudinal treatment-confounder feedback trajectories."""
    _,p=read_strict_json(Path(protocol_path));p=validate_gformula_protocol(p,_skip_enabled=_skip_enabled)
    if type(seed) is not int or not 0<=seed<2**32 or type(cases) is not int or not 100<=cases<=20000:_err('INVALID_GFORMULA_PROTOCOL','invalid seed or cases')
    check_destination(Path(out));rng=np.random.default_rng(seed)
    base=p.get('baseline_covariates',[]);cov=p['time_varying_covariates'];names=['subject_id','period','treatment','event','censored']+[c['name'] for c in base+cov]
    rows=[];comp=p.get('outcome',{}).get('competing_event_codes',[]);K=p['followup_periods']
    for i in range(cases):
        v={c['name']:int(rng.random()<.5) for c in base}
        l={c['name']:(int(rng.random()<.5) if c['kind']=='binary' else float(rng.normal(.7,.5))) for c in cov}
        history=[];last_a=0
        for k in range(K):
            marker=l[cov[0]['name']]
            lag1=history[-1][cov[0]['name']] if k and cov[0].get('lag_order',1)==2 else 0.
            lag2=history[-2][cov[0]['name']] if k>=2 and cov[0].get('lag_order',1)==2 else 0.
            a=int(rng.random()<expit(-.5+1.1*marker+.2*last_a+.15*lag1))
            p1,p2=_dgp_hazards(marker,a,lag1,lag2,bool(comp))
            censored=int(rng.random()<p.get('dgp_censoring_probability',.01))
            u=rng.random();event=0 if censored else (1 if u<p1 else (int(comp[0]) if p2 is not None and u<p1+p2 else 0))
            r={'subject_id':f'SYN-{i:06d}','period':k,'treatment':a,'event':event,'censored':censored,**v,**l};rows.append(r)
            if event or censored:break
            next_l={}
            for c in cov:
                name=c['name'];old=l[name]
                lag_two=history[-1][name] if k>=1 and c.get('lag_order',1)==2 else 0.
                contemporaneous=.1*sum(next_l.values())
                if c['kind']=='binary':next_l[name]=int(rng.random()<expit(-.3+1.1*old-.9*a+.2*lag_two+contemporaneous))
                else:next_l[name]=float(.35+.65*old-.4*a+.15*lag_two+contemporaneous+rng.normal(0,.35))
            history.append(dict(r));l=next_l;last_a=a
    with Path(out).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=names,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return {'status':'generated','case_count':cases,'period_rows':len(rows)}

def structural_oracle(p:dict,*,cases:int=200000,seed:int=7001):
    """Independent vectorized oracle using the exact synthetic structural equations."""
    p=validate_gformula_protocol(p)
    if type(cases) is not int or cases<200000:_err('INVALID_GFORMULA_PROTOCOL','oracle requires at least 200000 cases')
    rng=np.random.default_rng(seed);cov=p['time_varying_covariates'];K=p['followup_periods'];out={}
    initial={c['name']:(rng.binomial(1,.5,cases).astype(float) if c['kind']=='binary' else rng.normal(.7,.5,cases)) for c in cov}
    transition_u={(k,c['name']):rng.random(cases) for k in range(1,K) for c in cov if c['kind']=='binary'}
    transition_z={(k,c['name']):rng.normal(size=cases) for k in range(1,K) for c in cov if c['kind']=='continuous'}
    event_u=rng.random((K,cases));comp=bool(p.get('outcome',{}).get('competing_event_codes'))
    for g in p['interventions']:
        state={name:values.copy() for name,values in initial.items()};hist=[];survive=np.ones(cases,bool);cif=np.zeros(K);prior=np.zeros(cases,int)
        for k in range(K):
            marker=state[cov[0]['name']]
            if g['type']=='always_treat':a=np.ones(cases,int)
            elif g['type']=='never_treat':a=np.zeros(cases,int)
            else:
                val=state[g['covariate']];hit=val>=g['threshold'] if g['operator']=='>=' else val<=g['threshold']
                a=np.asarray(hit|(g.get('sustain_once_initiated',False)&(prior==1)),int)
            lag1=hist[-1][cov[0]['name']] if k and cov[0].get('lag_order',1)==2 else 0.
            lag2=hist[-2][cov[0]['name']] if k>=2 and cov[0].get('lag_order',1)==2 else 0.
            p1,p2=_dgp_hazards(marker,a,lag1,lag2,comp)
            event=(event_u[k]<p1)&survive
            other=(event_u[k]>=p1)&(event_u[k]<p1+p2)&survive if comp else np.zeros(cases,bool)
            cif[k]=(cif[k-1] if k else 0)+event.mean()
            survive &=~event&~other
            if k<K-1:
                new={}
                for c in cov:
                    name=c['name'];old=state[name]
                    lag_two=hist[-1][name] if k>=1 and c.get('lag_order',1)==2 else 0.
                    contemporaneous=.1*sum(new.values()) if new else 0.
                    if c['kind']=='binary':new[name]=(transition_u[k+1,name]<expit(-.3+1.1*old-.9*a+.2*lag_two+contemporaneous)).astype(float)
                    else:new[name]=.35+.65*old-.4*a+.15*lag_two+contemporaneous+.35*transition_z[k+1,name]
                hist.append({**state,'treatment':a});state=new;prior=a
        out[g['id']]=cif.tolist()
    return out
