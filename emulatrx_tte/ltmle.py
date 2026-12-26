"""Synthetic longitudinal TMLE teaching estimator with pre-truncation support gate."""
from __future__ import annotations
import html
import json
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq
from jsonschema import Draft202012Validator
from ._common import (
    ContractError,
    GateBlockedError,
    atomic_publish,
    atomic_write_bytes,
    atomic_write_text,
    check_destination,
    check_synthetic_execution_guard,
    is_ltmle_enabled,
    is_strict_number,
    json_bytes,
    read_strict_json,
)
from . import gformula as gf

class LTMLEPositivityBlocked(GateBlockedError):
    """Raised after aggregate-only support artifacts are published."""


LIMITATIONS = [
    'LTMLE 在序贯可交换性、纵向动态正值性及至少一组序贯 nuisance 模型（Q 或 g）正确时具有大样本渐近一致性；有限样本 N 不保证精确零偏倚，两组同时失配时同样有偏。',
    'g-formula 与 LTMLE 估计分歧仅提示模型设定敏感性或经验正值性脆弱，须核查逐期自然病程残差与累积权重分布，不能单凭差值唯一归因。',
    '纯合成方法学教学，不构成临床疗效或处方依据。',
]
NOTICE = ''.join(LIMITATIONS)

def _err(code, detail):
    raise ContractError(code, f'{code}: {detail}')

def validate_ltmle_protocol(p):
    if not is_ltmle_enabled(): _err('LTMLE_DISABLED','module disabled')
    if not isinstance(p,dict): _err('INVALID_LTMLE_PROTOCOL','object required')
    dropout=p.get('dgp_post_outcome_dropout_probability',0.)
    if not is_strict_number(dropout) or not 0<=dropout<=.5:_err('INVALID_LTMLE_PROTOCOL','invalid synthetic dropout probability')
    gf._safe_public(p)
    if p.get('data_mode')!='synthetic_only': _err('LTMLE_SYNTHETIC_ONLY','synthetic_only required')
    gate=p.get('positivity_gate')
    bound=gate.get('max_cumulative_ipw') if isinstance(gate,dict) else None
    if not is_strict_number(bound) or not 1<float(bound)<=500: _err('MISSING_PRESPECIFIED_CUMULATIVE_IPW_BOUND','explicit finite bound in (1,500] required')
    cal=p.get('calibration_gate')
    if not isinstance(cal,dict) or not is_strict_number(cal.get('max_abs_natural_course_cif_residual')) or not 0<float(cal['max_abs_natural_course_cif_residual'])<=.15: _err('MISSING_PRESPECIFIED_CALIBRATION_THRESHOLD','explicit threshold required')
    for c in p.get('baseline_covariates',[])+p.get('time_varying_covariates',[]):
        if isinstance(c,dict) and gf.FUTURE.search(str(c.get('name',''))): _err('FUTURE_COVARIATE_PROHIBITED','future covariate')
        if isinstance(c,dict) and 'assessed_period_offset' in c and (not is_strict_number(c['assessed_period_offset']) or c['assessed_period_offset']>0): _err('FUTURE_COVARIATE_PROHIBITED','future assessment')
    for intervention in p.get('interventions',[]):
        if isinstance(intervention,dict) and gf.FUTURE.search(str(intervention.get('covariate',''))):
            _err('FUTURE_COVARIATE_PROHIBITED','future intervention covariate')
    schema=json.loads((Path(__file__).resolve().parents[1]/'schemas'/'tte-ltmle-v1.schema.json').read_text())
    errors=list(Draft202012Validator(schema).iter_errors(p))
    if errors: _err('INVALID_LTMLE_PROTOCOL',f'{list(errors[0].path)}: {errors[0].message}')
    gp={k:v for k,v in p.items() if k not in ('positivity_gate','dgp_post_outcome_dropout_probability')}
    gp['model_specification']={}
    gp['time_varying_covariates']=[{k:v for k,v in c.items() if k!='assessed_period_offset'} for c in gp['time_varying_covariates']]
    try: gf.validate_gformula_protocol(gp,_skip_enabled=True)
    except ContractError as exc:
        code={"INVALID_GFORMULA_PROTOCOL":"INVALID_LTMLE_PROTOCOL","GFORMULA_SYNTHETIC_ONLY":"LTMLE_SYNTHETIC_ONLY"}.get(exc.code,exc.code)
        _err(code,str(exc))
    return p

def read_ltmle_cohort(path,p):
    validate_ltmle_protocol(p)
    gp={k:v for k,v in p.items() if k not in ('positivity_gate','dgp_post_outcome_dropout_probability')};gp['model_specification']={}
    gp['time_varying_covariates']=[{k:v for k,v in c.items() if k!='assessed_period_offset'} for c in gp['time_varying_covariates']]
    try: return gf.read_gformula_cohort(path,gp,_skip_enabled=True)
    except ContractError as e:
        code={'GFORMULA_SYNTHETIC_ONLY':'LTMLE_SYNTHETIC_ONLY','INVALID_GFORMULA_COHORT':'INVALID_LTMLE_COHORT','INVALID_GFORMULA_PROTOCOL':'INVALID_LTMLE_PROTOCOL'}.get(e.code,e.code)
        _err(code,str(e))

def _policy_action(regime, trajectory, period):
    previous=0
    for k in range(period+1):
        previous=gf._regime(regime,trajectory[k],previous)
    return previous

def _features(row,hist,p,*,action=None,for_g=False):
    r=dict(row)
    if action is not None:r['treatment']=action
    x=gf._features(r,hist,p,include_current=not for_g,include_biomarkers=not (p.get('model_specification',{}).get('omit_lag_or_biomarker_in_g',False) if for_g else p.get('model_specification',{}).get('omit_nonlinear_or_time_varying_in_q',False)))
    if not for_g and not p.get('model_specification',{}).get('omit_nonlinear_or_time_varying_in_q',False):
        current=[r[c['name']] for c in p['time_varying_covariates']]
        previous=[hist[-1][c['name']] if hist else 0. for c in p['time_varying_covariates']]
        for value in current+previous:
            x.extend((value*value,value*value*value,value*r['treatment']))
        if current:
            x.append(current[0]*previous[0])
    return np.asarray(x,float)

def _fit_binary(X,y):
    X_arr=np.asarray(X,float)
    y_arr=np.asarray(y,float)
    if X_arr.ndim!=2 or X_arr.shape[0]==0 or X_arr.shape[1]==0:
        raise RuntimeError('empty design matrix in LTMLE regression')
    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
        raise np.linalg.LinAlgError('non-finite design matrix or outcome in LTMLE regression')
    coef=gf._fit(X_arr,y_arr,'binary')[0]
    if not np.all(np.isfinite(coef)):
        raise np.linalg.LinAlgError('non-finite regression coefficients in LTMLE fit')
    return coef

def _se(ic):
    n=len(ic)
    return float(np.sqrt(np.dot(ic,ic)/(n*(n-1)))) if n>1 else float('nan')

def analyze_ltmle(data,p,*,bootstrap=False,_compare=True,_ignore_gate=False):
    validate_ltmle_protocol(p)
    by={}
    for r in data:by.setdefault(r['subject_id'],[]).append(r)
    subjects=list(by);n=len(subjects);K=p['followup_periods']
    rows=[(i,k,r,by[sid][:k]) for i,sid in enumerate(subjects) for k,r in enumerate(by[sid])]
    # Two censoring stages: within-period censoring and next-period observation among survivors.
    X=np.array([_features(r,h,p,for_g=True) for _,_,r,h in rows]); A=np.array([r['treatment'] for _,_,r,_ in rows])
    gcoef=_fit_binary(X,A);gprob=expit(X@gcoef)
    XC=np.column_stack((X,A)); C=np.array([1-r['censored'] for _,_,r,_ in rows]); ccoef=_fit_binary(XC,C);cprob=expit(XC@ccoef)
    eligible=[j for j,(i,k,r,h) in enumerate(rows) if not r['censored'] and not r['event'] and k<K-1]
    XR=XC[eligible];R=np.array([int(k+1<len(by[subjects[i]])) for i,k,r,h in (rows[j] for j in eligible)])
    rcoef=_fit_binary(XR,R) if len(R) else None
    rprob=expit(XC@rcoef) if rcoef is not None else np.ones(len(rows))
    index={(i,k):j for j,(i,k,_,_) in enumerate(rows)}
    gate=p['positivity_gate'];support={};blocked=False
    for regime in p['interventions']:
        weights={};follow=[];ess=[];minimum=1.;maxweight=0.;alive={i:True for i in range(n)};cum={i:1. for i in range(n)}
        for k in range(K):
            vals=[]
            for i in range(n):
                j=index.get((i,k))
                if j is None or not alive[i]:continue
                _,_,r,h=rows[j];action=_policy_action(regime,by[subjects[i]],k)
                prob=float(gprob[j] if action else 1-gprob[j]);joint=prob*float(cprob[j]);minimum=min(minimum,joint)
                if r['treatment']!=action or r['censored']:
                    alive[i]=False;continue
                if joint<=0:
                    cum[i]=float('inf')
                else:cum[i]/=joint
                weights[i,k]=cum[i];vals.append(cum[i]);maxweight=max(maxweight,cum[i])
                if k<K-1 and r['event']==0:
                    minimum=min(minimum,joint*float(rprob[j]))
                    cum[i]=cum[i]/float(rprob[j]) if rprob[j]>0 else float('inf')
                if r['event'] or (k+1>=len(by[subjects[i]])):alive[i]=False
            follow.append(len(vals));ess.append(float(sum(vals)**2/sum(v*v for v in vals)) if vals and all(np.isfinite(vals)) else 0.)
        support[regime['id']]={'followers_per_period':follow,'min_period_ess':min(ess),'minimum_conditional_adherence_probability':minimum,'max_observed_cumulative_ipw':maxweight if np.isfinite(maxweight) else 'infinite'}
        if min(follow)<gate.get('min_regime_followers_per_period',10) or minimum<gate.get('min_conditional_adherence_prob',.01) or not np.isfinite(maxweight) or maxweight>gate['max_cumulative_ipw'] or min(ess)<gate.get('min_effective_sample_size',30.):blocked=True
    suppressed=gf._needs_suppression(data,{**p,'min_regime_followers_per_period':10})
    diagnostics={'gate_status':'blocked' if blocked else 'passed','support_diagnostics':support,'period_diagnostics':gf._period_diagnostics(data,p),'limitations':LIMITATIONS}
    if suppressed:
        diagnostics=gf._suppress_counts(diagnostics)
        diagnostics['period_diagnostics']['n_unique_subjects']=gf.SMALL_CELL
        diagnostics['period_diagnostics']['n_period_rows']=gf.SMALL_CELL
        for regime_support in diagnostics['support_diagnostics'].values():
            for metric in ('min_period_ess','max_observed_cumulative_ipw','minimum_conditional_adherence_probability'):
                regime_support[metric]=gf.SMALL_CELL
    if blocked and not _ignore_gate:
        diagnostics['error_code']='DYNAMIC_POSITIVITY_OR_CUMULATIVE_WEIGHT_BLOCKED'
        return {'diagnostics':diagnostics,'estimates':None}
    estimates={}
    for regime in p['interventions']:
        check_synthetic_execution_guard()
        curve=[];ics=[]
        for horizon in range(1,K+1):
            check_synthetic_execution_guard()
            nextq={};residual=np.zeros(n)
            for k in range(horizon-1,-1,-1):
                known=[];Y=[];F=[];target=[];fitweight=[];ids=[]
                for i,sid in enumerate(subjects):
                    if k>=len(by[sid]):continue
                    r=by[sid][k];h=by[sid][:k];action=_policy_action(regime,by[subjects[i]],k)
                    target.append((i,_features(r,h,p,action=action)))
                    if r['censored']:continue
                    if k==horizon-1 or r['event']:
                        u=float(r['event']==1)
                    elif k+1<len(by[sid]):u=nextq[i]
                    else:continue
                    known.append(_features(r,h,p));Y.append(u)
                    w=support[regime['id']]
                    # Exact untruncated weight, with continuation factor for observed survivor pseudo-outcomes.
                    j=index[i,k];prod=1.;adherent=True
                    for s in range(k+1):
                        jj=index.get((i,s));rr=by[sid][s];hh=by[sid][:s];aa=_policy_action(regime,by[sid],s)
                        if rr['treatment']!=aa or rr['censored']:adherent=False;break
                        prod/=float((gprob[jj] if aa else 1-gprob[jj])*cprob[jj])
                        if s<k:prod/=float(rprob[jj])
                    if k<horizon-1 and r['event']==0:prod/=float(rprob[j])
                    F.append(adherent);fitweight.append(prod if adherent else 0.);ids.append(i)
                coef=_fit_binary(known,Y);q0={i:float(np.clip(expit(x@coef),1e-6,1-1e-6)) for i,x in target}
                mask=np.asarray(F,bool);ww=np.asarray(fitweight)[mask];yy=np.asarray(Y)[mask];qq=np.asarray([q0[i] for i in ids])[mask]
                if len(ww)==0:raise RuntimeError('positivity gate inconsistency')
                score=lambda e:float(np.dot(ww,yy-expit(logit(qq)+e)))
                epsilon=brentq(score,-40,40,xtol=1e-13) if score(-40)*score(40)<0 else (40. if score(40)>0 else -40.)
                nextq={i:float(expit(logit(q)+epsilon)) for i,q in q0.items()}
                for j,i in enumerate(ids):
                    if F[j]:residual[i]+=fitweight[j]*(Y[j]-nextq[i])
            qbase=np.array([nextq[i] for i in range(n)]);risk=float(qbase.mean());curve.append(risk);ics.append(residual+qbase-risk)
        estimates[regime['id']]={'cif_curve':curve,'risk':curve[-1],'eic_se':_se(ics[-1]),'eic_mean':float(np.mean(ics[-1])),'eic_ci_95':[curve[-1]-1.96*_se(ics[-1]),curve[-1]+1.96*_se(ics[-1])]}
        estimates[regime['id']]['_ic']=ics[-1]
    ref=estimates[p['reference_regime_id']]
    refic=ref['_ic']
    for item in estimates.values():
        item['risk_difference']=item['risk']-ref['risk'];item['risk_ratio']=item['risk']/ref['risk'] if ref['risk'] else None
        rdic=item['_ic']-refic;rdse=_se(rdic)
        item['rd_eic_ci_95']=[item['risk_difference']-1.96*rdse,item['risk_difference']+1.96*rdse]
        if item['risk']>0 and ref['risk']>0:
            logse=_se(item['_ic']/item['risk']-refic/ref['risk'])
            item['rr_eic_ci_95']=[float(np.exp(np.log(item['risk_ratio'])-1.96*logse)),float(np.exp(np.log(item['risk_ratio'])+1.96*logse))]
        else:item['rr_eic_ci_95']=None
        item.pop('_ic')
    if bootstrap:
        rng=np.random.default_rng(p.get('seed',42)+501);draws={name:[] for name in estimates}
        target_boots=int(p.get('bootstrap_iterations',60))
        valid_boots=0;failed_boots=0
        min_valid_floor=min(5,max(2,target_boots))
        for _ in range(target_boots):
            check_synthetic_execution_guard()
            try:
                picks=rng.integers(0,n,n)
                sample=[dict(r,subject_id=f'SYN-BOOT-{j:06d}') for j,ix in enumerate(picks) for r in by[subjects[int(ix)]]]
                boot_res=analyze_ltmle(sample,p,bootstrap=False,_compare=False,_ignore_gate=True)
                draw=boot_res.get('estimates')
                if not isinstance(draw,dict):
                    failed_boots+=1
                    continue
                boot_rows={}
                valid_draw=True
                for name in estimates:
                    item_d=draw.get(name)
                    if not isinstance(item_d,dict):
                        valid_draw=False;break
                    risk_val=item_d.get('risk');rd_val=item_d.get('risk_difference');rr_val=item_d.get('risk_ratio')
                    if not (is_strict_number(risk_val) and is_strict_number(rd_val)):
                        valid_draw=False;break
                    rr_num=float(rr_val) if is_strict_number(rr_val) else float('nan')
                    boot_rows[name]=[float(risk_val),float(rd_val),rr_num]
                if not valid_draw:
                    failed_boots+=1
                    continue
                for name,row_vals in boot_rows.items():
                    draws[name].append(row_vals)
                valid_boots+=1
            except (np.linalg.LinAlgError,ValueError,ZeroDivisionError,RuntimeError,FloatingPointError,ContractError,IndexError):
                failed_boots+=1
                continue
        bootstrap_sufficient=valid_boots>=min_valid_floor
        diagnostics['bootstrap_diagnostics']={
            'requested_iterations':target_boots,
            'valid_iterations':valid_boots,
            'failed_iterations':failed_boots,
            'min_valid_iterations_floor':min_valid_floor,
            'sufficient':bootstrap_sufficient,
            'status':'ok' if bootstrap_sufficient else 'insufficient_valid_draws',
        }
        for name,item in estimates.items():
            if bootstrap_sufficient:
                arr=np.asarray(draws[name],float)
                item['cluster_bootstrap_ci_95']={key:[float(np.quantile(arr[:,j],.025)),float(np.quantile(arr[:,j],.975))] for j,key in enumerate(('risk','risk_difference','risk_ratio')) if np.all(np.isfinite(arr[:,j]))}
                bse=float(np.std(arr[:,0],ddof=1)) if arr.shape[0]>1 else 0.0
                item['se_ratio_eic_over_bootstrap']=float(item['eic_se']/bse) if (bse>0 and np.isfinite(bse) and np.isfinite(item['eic_se'])) else None
            else:
                item['cluster_bootstrap_ci_95']=None
                item['se_ratio_eic_over_bootstrap']=None
    gp={k:v for k,v in p.items() if k not in ('positivity_gate','dgp_post_outcome_dropout_probability')};gp['model_specification']={}
    gp['time_varying_covariates']=[{k:v for k,v in c.items() if k!='assessed_period_offset'} for c in gp['time_varying_covariates']]
    comparison={}
    try:
        gf_result=gf.analyze_gformula(data,gp,bootstrap=False,_skip_enabled=True) if _compare else None
        calibrated=gf_result['gate_status']=='passed' if gf_result else False
        for name,item in estimates.items():
            gitem=(gf_result.get('estimates') or {}).get(name) if gf_result else None
            grisk=gitem['risk'] if gitem else None
            comparison[name]={'ltmle_risk':item['risk'],'gformula_risk':grisk,
                              'abs_estimator_divergence':abs(item['risk']-grisk) if grisk is not None else None,
                              'gformula_natural_course_calibrated':calibrated}
        if gf_result:
            diagnostics['gformula_natural_course']=gf_result.get('natural_course')
            diagnostics['gformula_cif_curves']={name:row['cif_curve'] for name,row in (gf_result.get('estimates') or {}).items()}
    except (ContractError, ValueError, RuntimeError) as exc:
        diagnostics['gformula_comparison_error']=str(exc).split(':',1)[0]
    diagnostics['gformula_vs_ltmle_contrast']=comparison
    return {'diagnostics':diagnostics,'estimates':estimates}

def run_ltmle(protocol_path,cohort_path,out):
    _,p=read_strict_json(Path(protocol_path));validate_ltmle_protocol(p);check_destination(Path(out))
    data=read_ltmle_cohort(cohort_path,p);result=analyze_ltmle(data,p,bootstrap=True)
    svg_text=None
    if result['estimates'] is not None:
        colors=['#167d9d','#d66a39','#7265a7','#34835d'];curves=[]
        for idx,(name,item) in enumerate(result['estimates'].items()):
            for method,values,dash in [('LTMLE',item['cif_curve'],''),('g-formula',result['diagnostics'].get('gformula_cif_curves',{}).get(name), ' stroke-dasharray="5 3"')]:
                if values is None:continue
                denom=max(1,len(values)-1)
                points=' '.join(f'{40.0+320.0*j/denom:.3f},{180.0-140.0*v:.3f}' for j,v in enumerate(values))
                curves.append(f'<polyline fill="none" stroke="{colors[idx%len(colors)]}" stroke-width="2"{dash} points="{points}"/>')
        svg_text='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200" width="100%" height="auto" style="max-width:100%;height:auto;display:block">'+''.join(curves)+'</svg>'
    css='body{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;color:#17354b;line-height:1.5}table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #d5e1e8;padding:.5rem;text-align:left}th{background:#e9f2f5}.warn{background:#fff0e8;padding:1rem}'
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>纵向 LTMLE 与 g-formula 对照</title><style>',css,'</style><main><h1>纵向 LTMLE 与 g-formula 对照</h1><p class="warn">',html.escape(NOTICE),'</p>']
    parts.append('<section><h2>动态支撑与截尾前权重门禁</h2><table><tr><th>策略</th><th>逐期遵循人数</th><th>最小 ESS</th><th>最小条件概率</th><th>最大累积逆概率权重</th></tr>')
    for name,row in result['diagnostics']['support_diagnostics'].items():
        parts.append('<tr><td>'+html.escape(name)+'</td>'+''.join('<td>'+html.escape(str(row[key]))+'</td>' for key in ('followers_per_period','min_period_ess','minimum_conditional_adherence_probability','max_observed_cumulative_ipw'))+'</tr>')
    parts.append('</table></section>')
    if result['estimates'] is None:parts.append('<p class="warn">统计门禁阻断：不发布反事实策略点估计或曲线。</p>')
    else:
        parts.append('<section><h2>LTMLE 与参数化 g-formula 并排对照</h2><table><tr><th>策略</th><th>LTMLE 风险</th><th>g-formula 风险</th><th>绝对分歧</th><th>自然病程校准</th></tr>')
        for name,row in result['diagnostics'].get('gformula_vs_ltmle_contrast',{}).items():
            parts.append('<tr><td>'+html.escape(name)+'</td>'+''.join('<td>'+html.escape(str(row[key]))+'</td>' for key in ('ltmle_risk','gformula_risk','abs_estimator_divergence','gformula_natural_course_calibrated'))+'</tr>')
        parts.append('</table></section>')
        natural=result['diagnostics'].get('gformula_natural_course') or []
        if natural:
            parts.append('<section><h2>g-formula 自然病程逐期校准残差</h2><table><tr><th>期末</th><th>观测 CIF</th><th>推演 CIF</th><th>绝对残差</th><th>标准化残差</th></tr>')
            for row in natural:
                parts.append('<tr>'+''.join('<td>'+html.escape(str(row[key]))+'</td>' for key in ('time','observed_cif','predicted_cif','absolute_residual','standardized_residual'))+'</tr>')
            parts.append('</table></section>')
        parts.append('<section><h2>受试者聚类 EIC 与整群 Bootstrap</h2><table><tr><th>策略</th><th>累计发生率曲线</th><th>95% EIC CI</th><th>95% Bootstrap CI</th><th>风险差</th><th>风险比</th></tr>')
        for name,row in result['estimates'].items():
            cells=(row['cif_curve'],row['eic_ci_95'],row.get('cluster_bootstrap_ci_95'),row['risk_difference'],row['risk_ratio'])
            parts.append('<tr><td>'+html.escape(name)+'</td>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in cells)+'</tr>')
        parts.append('</table></section>')
    parts.append('</main></html>');body=''.join(parts)
    from .executive_dossier import validate_ltmle_executive_dossier_html
    validated_report=validate_ltmle_executive_dossier_html(body)
    def _populate(stage: Path) -> None:
        atomic_write_bytes(stage/'ltmle_diagnostics.json',json_bytes(result['diagnostics']))
        if result['estimates'] is not None:
            atomic_write_bytes(stage/'ltmle_estimates.json',json_bytes({**result['estimates'],'limitations':LIMITATIONS}))
            atomic_write_text(stage/'ltmle_vs_gformula_cif.svg',svg_text)
        atomic_write_text(stage/'ltmle_report.html',validated_report)
    atomic_publish(Path(out),_populate)
    if result['estimates'] is None:raise LTMLEPositivityBlocked('DYNAMIC_POSITIVITY_OR_CUMULATIVE_WEIGHT_BLOCKED','DYNAMIC_POSITIVITY_OR_CUMULATIVE_WEIGHT_BLOCKED: support gate blocked')
    return result,0

def generate_synthetic_ltmle_cohort(protocol_path,seed,cases,out):
    _,p=read_strict_json(Path(protocol_path));validate_ltmle_protocol(p)
    gp={k:v for k,v in p.items() if k not in ('positivity_gate','dgp_post_outcome_dropout_probability')};gp['model_specification']={}
    gp['time_varying_covariates']=[{k:v for k,v in c.items() if k!='assessed_period_offset'} for c in gp['time_varying_covariates']]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'g.json';path.write_bytes(json_bytes(gp))
        result=gf.generate_synthetic_gformula_cohort(path,seed,cases,out,_skip_enabled=True)
    dropout=p.get('dgp_post_outcome_dropout_probability',0.)
    if dropout:
        import csv
        rng=np.random.default_rng(seed+90211)
        with Path(out).open(encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
        retained=[];dropped=set()
        for row in rows:
            sid=row['subject_id']
            if sid in dropped:continue
            retained.append(row)
            if row['event']=='0' and row['censored']=='0' and rng.random()<dropout:
                dropped.add(sid)
        with Path(out).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(retained)
        result['period_rows']=len(retained)
    return result

def calibrate_eic_coverage(protocol_path, oracle_risk, regime_id, *, repetitions=200, cases=3000, seed=91000):
    """Deterministic independent synthetic repeats; report actual EIC interval coverage."""
    import tempfile
    if type(repetitions) is not int or repetitions!=200:
        _err('INVALID_LTMLE_PROTOCOL','coverage calibration requires R=200')
    if not is_strict_number(oracle_risk) or not 0<=oracle_risk<=1:
        _err('INVALID_LTMLE_PROTOCOL','finite oracle risk required')
    _,p=read_strict_json(Path(protocol_path));validate_ltmle_protocol(p)
    if regime_id not in {g['id'] for g in p['interventions']}:
        _err('INVALID_LTMLE_PROTOCOL','unknown regime')
    hits=0;usable=0
    with tempfile.TemporaryDirectory(prefix='emulatrx-ltmle-calibration-') as tmp:
        csvpath=Path(tmp)/'cohort.csv'
        for rep in range(repetitions):
            generate_synthetic_ltmle_cohort(protocol_path,seed+rep,cases,csvpath)
            result=analyze_ltmle(read_ltmle_cohort(csvpath,p),p,_compare=False)
            if result['estimates'] is None:
                csvpath.unlink();continue
            lo,hi=result['estimates'][regime_id]['eic_ci_95']
            hits+=int(lo<=oracle_risk<=hi);usable+=1
            csvpath.unlink()
    return {'repetitions':repetitions,'usable_repetitions':usable,'covered':hits,
            'empirical_coverage':hits/usable if usable else None,
            'within_prespecified_range':bool(usable==repetitions and .910<=hits/repetitions<=.990)}
