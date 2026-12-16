"""Synthetic-only longitudinal parametric g-formula with fail-closed diagnostics."""
from __future__ import annotations
import csv
import html
import math
from pathlib import Path
import re
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import minimize
from ._common import ContractError, GateBlockedError, is_strict_number, json_bytes, read_strict_json, check_destination, is_gformula_enabled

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
def validate_gformula_protocol(p):
    if not is_gformula_enabled(): _err('GFORMULA_DISABLED','module disabled')
    if not isinstance(p,dict): _err('INVALID_GFORMULA_PROTOCOL','object required')
    _safe_public(p)
    if p.get('data_mode')!='synthetic_only': _err('GFORMULA_SYNTHETIC_ONLY','synthetic_only required')
    K=p.get('followup_periods',p.get('trial_followup_periods'))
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
    for name,lo,hi,default in [('mc_size',2000,50000,10000),('bootstrap_iterations',40,500,100),('seed',0,2**32-1,42)]:
        x=p.get(name,default)
        if type(x) is not int or not lo<=x<=hi: _err('INVALID_GFORMULA_PROTOCOL',f'invalid {name}')
    model=p.get('model_specification',{})
    if not isinstance(model,dict) or set(model)-{'omit_time_varying_from_hazard','omit_prior_treatment_from_transition'} or any(type(v) is not bool for v in model.values()): _err('INVALID_GFORMULA_PROTOCOL','invalid model specification')
    cov=p.get('time_varying_covariates',[])
    if not isinstance(cov,list) or not cov: _err('INVALID_GFORMULA_PROTOCOL','time_varying_covariates required')
    for c in cov:
        if not isinstance(c,dict) or not isinstance(c.get('name'),str) or FUTURE.search(c['name']) or c.get('kind') not in ('binary','continuous') or type(c.get('lag_order',1)) is not int or c.get('lag_order',1) not in (1,2): _err('FUTURE_COVARIATE_PROHIBITED','invalid time-varying covariate')
    base=p.get('baseline_covariates',[])
    if not isinstance(base,list): _err('INVALID_GFORMULA_PROTOCOL','baseline_covariates must be a list')
    for c in base:
        if not isinstance(c,dict) or not isinstance(c.get('name'),str) or FUTURE.search(c['name']) or not is_strict_number(c.get('assessed_period_offset')) or c['assessed_period_offset']>0: _err('FUTURE_COVARIATE_PROHIBITED','invalid baseline assessment offset')
    codes=p.get('outcome',{}).get('competing_event_codes',[])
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
    return p

def read_gformula_cohort(path,p):
    p=validate_gformula_protocol(p); data=[]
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
    last={}; terminal=set()
    for r in data:
        sid=r['subject_id'];k=r['period']
        if k!=last.get(sid,-1)+1 or sid in terminal: _err('INVALID_GFORMULA_COHORT','period gap, duplicate or post-terminal row')
        last[sid]=k
        if r['event'] or r['censored']: terminal.add(sid)
    return data

def _features(r,history,p,*,include_current=True):
    x=[1.,float(r['period'])/p['followup_periods']]
    x += [r[c['name']] for c in p.get('baseline_covariates',[])]
    x += [r[c['name']] for c in p['time_varying_covariates']]
    x += [history[-1]['treatment'] if history else 0.,sum(h['treatment'] for h in history)]
    if include_current: x += [r['treatment']]
    return x

def _outcome_features(r,history,p):
    x=_features(r,history,p)
    if p.get('model_specification',{}).get('omit_time_varying_from_hazard'):
        start=2+len(p.get('baseline_covariates',[]));del x[start:start+len(p['time_varying_covariates'])]
    return x

def _fit(X,y,kind):
    X=np.asarray(X,float);y=np.asarray(y,float)
    if kind=='continuous':
        b=np.linalg.lstsq(X,y,rcond=None)[0];sigma=float(np.std(y-X@b,ddof=min(X.shape[1],len(y)-1))) if len(y)>1 else 0.
        return b,sigma
    def fun(b):
        z=X@b;return float(np.logaddexp(0,z).sum()-y@z+1e-5*(b@b)), X.T@(expit(z)-y)+2e-5*b
    fit=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B');return fit.x,0.

def _model(data,p):
    by={}
    for r in data: by.setdefault(r['subject_id'],[]).append(r)
    transition={}
    for c in p['time_varying_covariates']:
        X=[];y=[]
        for traj in by.values():
            for k in range(1,len(traj)):
                prev=traj[k-1];cur=traj[k]
                x=[1.,k/p['followup_periods']]+[cur[b['name']] for b in p.get('baseline_covariates',[])]+[prev[v['name']] for v in p['time_varying_covariates']]+[0. if p.get('model_specification',{}).get('omit_prior_treatment_from_transition') else prev['treatment'],sum(t['treatment'] for t in traj[:k])]
                if c.get('lag_order',1)==2: x += [traj[max(0,k-2)][c['name']]]
                X.append(x);y.append(cur[c['name']])
        transition[c['name']]=_fit(X,y,c['kind']) if X else (np.zeros(4+len(p.get('baseline_covariates',[]))+len(p['time_varying_covariates'])+(c.get('lag_order',1)==2)),0.)
    X=[];A=[];H=[];Y=[]
    for traj in by.values():
        for k,r in enumerate(traj):
            hist=traj[:k];X.append(_features(r,hist,p,include_current=False));A.append(r['treatment']);H.append(_outcome_features(r,hist,p));Y.append(r['event'])
    propensity=_fit(X,A,'binary')[0]
    codes=[1]+p.get('outcome',{}).get('competing_event_codes',[])
    hazards={code:_fit(H,[int(y==code) for y in Y],'binary')[0] for code in codes}
    return transition,propensity,hazards

def _regime(g,r,previous):
    typ=g['type']
    if typ=='always_treat': return 1
    if typ=='never_treat': return 0
    val=r[g['covariate']];hit=val>=g['threshold'] if g['operator']=='>=' else val<=g['threshold']
    return int(hit or (g.get('sustain_once_initiated',False) and previous))

def _simulate(data,p,models,g,seed):
    trans,prop,haz=models;K=p['followup_periods'];M=p.get('mc_size',10000);rng=np.random.default_rng(seed)
    baseline=[r for r in data if r['period']==0];chosen=rng.integers(0,len(baseline),M);cur=[dict(baseline[i]) for i in chosen];history=[[] for _ in range(M)]
    S=np.ones(M);C=np.zeros(M);curve=[];min_prob=1.;extrap=np.zeros(M,bool)
    bounds={}
    for k in range(1,K):
        for c in p['time_varying_covariates']:
            if c['kind']=='continuous':
                vals=[r[c['name']] for r in data if r['period']==k]
                if vals: bounds[k,c['name']]=np.quantile(vals,[.005,.995])
    for k in range(K):
        if k:
            for j,r in enumerate(cur):
                prev=history[j][-1]
                for c in p['time_varying_covariates']:
                    b,sigma=trans[c['name']]
                    x=[1.,k/K]+[r[z['name']] for z in p.get('baseline_covariates',[])]+[prev[z['name']] for z in p['time_varying_covariates']]+[0. if p.get('model_specification',{}).get('omit_prior_treatment_from_transition') else prev['treatment'],sum(t['treatment'] for t in history[j])]
                    if c.get('lag_order',1)==2: x += [history[j][max(0,k-2)][c['name']]]
                    value=float(np.dot(x,b))
                    r[c['name']]=float(rng.normal(value,sigma)) if c['kind']=='continuous' else int(rng.random()<expit(value))
                    if (k,c['name']) in bounds:
                        lo,hi=bounds[k,c['name']];extrap[j]|=r[c['name']]<lo or r[c['name']]>hi
        for j,r in enumerate(cur):
            r['period']=k;prob=float(expit(np.dot(_features(r,history[j],p,include_current=False),prop)))
            u=rng.random();a=int(u<prob) if g is None else _regime(g,r,history[j][-1]['treatment'] if history[j] else 0)
            if g is not None: min_prob=min(min_prob,prob if a else 1-prob)
            r['treatment']=a
            h=np.array([expit(np.dot(_outcome_features(r,history[j],p),b)) for b in haz.values()]);h=h/(1+h.sum()) if len(h)>1 else np.clip(h,0.,1.-1e-12)
            C[j]+=S[j]*h[0];S[j]*=1-h.sum();history[j].append(dict(r))
        curve.append(float(C.mean()))
    return curve,min_prob,float(extrap.mean())

def _observed(data,p):
    K=p['followup_periods'];risk=len({r['subject_id'] for r in data});surv=1.;cif=0.;curve=[];se=[]
    for k in range(K):
        rows=[r for r in data if r['period']==k];n=len(rows)
        if n:
            e=sum(r['event']==1 for r in rows);all_events=sum(r['event']!=0 for r in rows)
            cif+=surv*e/n;surv*=1-all_events/n
        curve.append(cif);se.append(math.sqrt(max(cif*(1-cif),1e-8)/max(risk,1)))
    return curve,se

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

def _period_diagnostics(data,p):
    cells=[{'period':k,'treatment':a,'count':sum(r['period']==k and r['treatment']==a for r in data)} for k in range(p['followup_periods']) for a in (0,1)]
    primary={j for j,c in enumerate(cells) if c['count']<5};comp=set();hidden=sum(cells[j]['count'] for j in primary)
    if primary:
        candidates=sorted((j for j,c in enumerate(cells) if c['count']>=5),key=lambda j:(0 if cells[j]['count']>=6 else 1,cells[j]['count'],j))
        for j in candidates:
            if comp and hidden>=len(primary)+5*len(comp)+1:break
            comp.add(j);hidden+=cells[j]['count']
    possible=bool(comp) and hidden>=len(primary)+5*len(comp)+1
    for j in primary:cells[j]['count']='suppressed_primary'
    for j in comp:cells[j]['count']='suppressed_complementary'
    total=sum(1 for r in data if r['period']==0)
    return {'period_treatment_cells':cells,'n_unique_subjects':'suppressed_complementary' if primary or any(cells[j]['period']==0 for j in comp) else total,'n_period_rows':'suppressed_complementary' if primary and not possible else len(data)}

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

def analyze_gformula(data,p,*,bootstrap=True):
    p=validate_gformula_protocol(p);models=_model(data,p);obs,se=_observed(data,p);nc,_,_= _simulate(data,p,models,None,p.get('seed',42));threshold=p['calibration_gate']['max_abs_natural_course_cif_residual'];zlim=p['calibration_gate'].get('max_standardized_cif_z',3.)
    diagnostics=[{'time':i+1,'observed_cif':obs[i],'predicted_cif':nc[i],'absolute_residual':abs(obs[i]-nc[i]),'standardized_residual':abs(obs[i]-nc[i])/se[i]} for i in range(len(nc))]
    out={'status':'passed','gate_status':'passed','natural_course':diagnostics,'period_diagnostics':_period_diagnostics(data,p),'primary_time':p['followup_periods'],'estimates':None}
    if any(d['absolute_residual']>threshold or d['standardized_residual']>zlim for d in diagnostics):
        out.update(status='blocked',gate_status='blocked',error_code='NATURAL_COURSE_MISCALIBRATION_BLOCKED');return out
    regimes={}
    for g in p['interventions']:
        curve,minimum,extrap=_simulate(data,p,models,g,p.get('seed',42));followers=_followers(data,p,g)
        regimes[g['id']]={'cif_curve':curve,'risk':curve[-1],'followers_per_period':followers,'minimum_adherence_probability':minimum,'extrapolated_trajectory_fraction':extrap}
        if min(followers)<p.get('min_regime_followers_per_period',10) or _dynamic_zero_support(data,p,g) or minimum<p.get('min_conditional_adherence_prob',.01) or extrap>p.get('max_extrapolated_trajectory_fraction',.05):
            out.update(status='blocked',gate_status='blocked',error_code='DYNAMIC_POSITIVITY_OR_EXTRAPOLATION_BLOCKED',support_diagnostics={name:{k:((['suppressed_complementary']*len(v) if any(x<5 for x in v) else v) if k=='followers_per_period' else v) for k,v in item.items() if k not in ('cif_curve','risk')} for name,item in regimes.items()});return out
    ref=regimes[p['reference_regime_id']]['risk']
    for item in regimes.values():item['risk_difference']=item['risk']-ref;item['risk_ratio']=item['risk']/ref if ref else None
    if bootstrap:
        by={}
        for r in data: by.setdefault(r['subject_id'],[]).append(r)
        clusters=list(by.values());rng=np.random.default_rng(p.get('seed',42)+501)
        draws={name:[] for name in regimes}
        for b in range(p.get('bootstrap_iterations',100)):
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
    return _safe_public(out)

def run_gformula(protocol_path,cohort_path,out):
    _,p=read_strict_json(Path(protocol_path));p=validate_gformula_protocol(p);check_destination(Path(out));data=read_gformula_cohort(Path(cohort_path),p);result=analyze_gformula(data,p)
    out=Path(out);out.mkdir();(out/'gformula_natural_course.json').write_bytes(json_bytes(_safe_public({k:v for k,v in result.items() if k not in ('estimates','comparison_tiers')})))
    if result['estimates'] is not None:
        (out/'gformula_estimates.json').write_bytes(json_bytes(_safe_public({**result['estimates'],'comparison_tiers':result.get('comparison_tiers')})))
        paths=[]
        palette=['#167d9d','#d66a39','#7265a7','#34835d']
        for i,(name,item) in enumerate(result['estimates'].items()):
            coords=' '.join(f'{40+80*j},{180-140*v:.3f}' for j,v in enumerate(item['cif_curve']))
            paths.append(f'<polyline fill="none" stroke="{palette[i]}" stroke-width="2" points="{coords}"/>')
        svg='<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200" viewBox="0 0 400 200">'+''.join(paths)+'</svg>'
        (out/'gformula_cif_curves.svg').write_text(_safe_public(svg),encoding='utf-8')
    body=html.escape(str(_safe_public(result))); banner='<h1 style="color:#b91c1c">GATE BLOCKED</h1>' if result['gate_status']=='blocked' else '<h1 style="color:#166534">GATE PASSED</h1>'; report='<!doctype html><title>G-formula diagnostics</title>'+banner+'<pre>'+body+'</pre>'; (out/'gformula_report.html').write_text(_safe_public(report),encoding='utf-8')
    if result['gate_status']=='blocked':
        code=result['error_code'];raise GateBlockedError(code,f'{code}: statistical gate blocked')
    return result,0

def generate_synthetic_gformula_cohort(protocol_path:Path,seed:int,cases:int,out:Path):
    """Generate deterministic treatment-confounder feedback trajectories."""
    _,p=read_strict_json(Path(protocol_path));p=validate_gformula_protocol(p)
    if type(seed) is not int or not 0<=seed<2**32 or type(cases) is not int or not 100<=cases<=20000:_err('INVALID_GFORMULA_PROTOCOL','invalid seed or cases')
    check_destination(Path(out));rng=np.random.default_rng(seed)
    base=p.get('baseline_covariates',[]);cov=p['time_varying_covariates'];names=['subject_id','period','treatment','event','censored']+[c['name'] for c in base+cov]
    rows=[];comp=p.get('outcome',{}).get('competing_event_codes',[])
    for i in range(cases):
        v={c['name']:int(rng.random()<.5) for c in base}
        l={c['name']:(int(rng.random()<.5) if c['kind']=='binary' else float(rng.normal(.7,.5))) for c in cov}
        last=0
        for k in range(p['followup_periods']):
            marker=l[cov[0]['name']]
            a=int(rng.random()<expit(-.5+1.1*marker+.2*last))
            event=int(rng.random()<expit(-3+.9*marker-.55*a))
            if not event and comp and rng.random()<.015:event=int(comp[0])
            censored=int(not event and rng.random()<.01)
            r={'subject_id':f'SYN-{i:06d}','period':k,'treatment':a,'event':event,'censored':censored,**v,**l};rows.append(r)
            if event or censored:break
            for c in cov:
                name=c['name']
                if c['kind']=='binary':l[name]=int(rng.random()<expit(-.3+1.1*l[name]-.9*a))
                else:l[name]=float(.35+.65*l[name]-.8*a+rng.normal(0,.35))
            last=a
    with Path(out).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=names,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return {'status':'generated','case_count':cases,'period_rows':len(rows)}

def structural_oracle(p:dict,*,cases:int=200000,seed:int=7001):
    """Independent large-sample known-DGP risk under each deterministic strategy."""
    p=validate_gformula_protocol(p)
    if type(cases) is not int or cases<200000:_err('INVALID_GFORMULA_PROTOCOL','oracle requires at least 200000 cases')
    rng=np.random.default_rng(seed);cov=p['time_varying_covariates'];K=p['followup_periods'];out={}
    base_marker=rng.normal(.7,.5,cases);noise=rng.normal(size=(K,cases));event_u=rng.random((K,cases));comp_u=rng.random((K,cases))
    for g in p['interventions']:
        marker=base_marker.copy();survive=np.ones(cases,bool);cif=np.zeros(K);prior=np.zeros(cases,int)
        for k in range(K):
            if g['type']=='always_treat':a=np.ones(cases,int)
            elif g['type']=='never_treat':a=np.zeros(cases,int)
            else:
                hit=marker>=g['threshold'] if g['operator']=='>=' else marker<=g['threshold'];a=np.asarray(hit|(g.get('sustain_once_initiated',False)&(prior==1)),int)
            event=(event_u[k]<expit(-3+.9*marker-.55*a))&survive
            other=(comp_u[k]<.015)&survive&~event if p.get('outcome',{}).get('competing_event_codes') else np.zeros(cases,bool)
            cif[k]=((~survive & False)|event).sum() /cases+(cif[k-1] if k else 0)
            survive &=~event&~other;marker=.35+.65*marker-.8*a+.35*noise[k];prior=a
        out[g['id']]=cif.tolist()
    return out
