"""Focused LTMLE protocol, gate, and deterministic synthetic smoke checks."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from emulatrx_tte._common import ContractError, GateBlockedError
from emulatrx_tte.ltmle import validate_ltmle_protocol, read_ltmle_cohort, analyze_ltmle, generate_synthetic_ltmle_cohort

ROOT=Path(__file__).resolve().parents[1]

class LTMLETests(unittest.TestCase):
    def setUp(self):
        self.p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())

    def test_required_bound(self):
        p=copy.deepcopy(self.p);del p['positivity_gate']['max_cumulative_ipw']
        with self.assertRaises(ContractError) as cm:validate_ltmle_protocol(p)
        self.assertEqual(cm.exception.code,'MISSING_PRESPECIFIED_CUMULATIVE_IPW_BOUND')

    def test_schema_and_public_rejections(self):
        for change,code in [({'extra':1},'INVALID_LTMLE_PROTOCOL'),({'rows':[]},'ROW_LEVEL_DATA_PROHIBITED'),({'data_mode':'real'},'LTMLE_SYNTHETIC_ONLY')]:
            p=copy.deepcopy(self.p);p.update(change)
            with self.subTest(change=change),self.assertRaises(ContractError) as cm:validate_ltmle_protocol(p)
            self.assertEqual(cm.exception.code,code)

    def test_gate_prevents_estimates(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'cohort.csv'; pp=Path(d)/'p.json';pp.write_text(json.dumps(self.p))
            generate_synthetic_ltmle_cohort(pp,42,500,path)
            data=read_ltmle_cohort(path,self.p)
            result=analyze_ltmle(data,self.p)
            self.assertEqual(result['diagnostics']['gate_status'],'blocked')
            self.assertIsNone(result['estimates'])


class LTMLESurfaceTests(unittest.TestCase):
    def test_http_failure_mapping_and_rollback(self):
        import base64,importlib,os
        from unittest import mock
        from starlette.testclient import TestClient
        p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'web').write_text('w'*40);(root/'mcp').write_text('m'*40)
            env={'EMULATRX_RUNS_DIR':str(root/'runs'),'EMULATRX_WEB_PASSWORD_FILE':str(root/'web'),'EMULATRX_MCP_TOKEN_FILE':str(root/'mcp'),'EMULATRX_ALLOWED_HOSTS':'testserver','EMULATRX_CODE_COMMIT':'c'*40,'EMULATRX_CODE_DIRTY':'false'}
            with mock.patch.dict(os.environ,env):
                from emulatrx_preview import app
                service=importlib.reload(app)
                auth={'Authorization':'Basic '+base64.b64encode(('preview:'+'w'*40).encode()).decode()}
                with TestClient(service.app) as client:
                    url='/api/v1/tte/ltmle/run-synthetic'
                    bad=copy.deepcopy(p);bad['data_mode']='real'
                    self.assertEqual(client.post(url,headers=auth,json={'protocol':bad}).status_code,403)
                    bad=copy.deepcopy(p);del bad['positivity_gate']['max_cumulative_ipw']
                    self.assertEqual(client.post(url,headers=auth,json={'protocol':bad}).status_code,422)
                    bad_csv='subject_id,period,treatment,event,censored,baseline_risk,biomarker\nREAL-1,0,0,0,0,0,0\n'
                    self.assertEqual(client.post(url,headers=auth,json={'protocol':p,'cohort_csv':bad_csv}).status_code,403)
                    result=client.post(url,headers=auth,json={'protocol':p,'cases':500});self.assertEqual(result.status_code,200)
                    run_id=result.json()['run_id'];self.assertEqual(result.json()['gate_status'],'blocked')
                    self.assertEqual(client.get(f'/runs/{run_id}/report',headers=auth).status_code,200)
                    self.assertEqual(client.get(f'/api/v1/tte/runs/{run_id}/executive-dossier?download=1',headers=auth).status_code,200)
                    mcp_auth={'Authorization':'Bearer '+'m'*40,'Accept':'application/json, text/event-stream'}
                    summary=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':'get_tte_result_summary','arguments':{'run_id':run_id}}})
                    self.assertEqual(summary.status_code,200)
                    self.assertIn('ltmle',summary.text)
                    self.assertIn('blocked',summary.text)
                    self.assertIn('null',summary.text)
                    resources=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':2,'method':'resources/list','params':{}})
                    self.assertIn('emulatrx://schemas/tte-ltmle-v1',resources.text)
                    report=service.runner._path(run_id)/'ltmle_report.html'
                    if report.exists():
                        report.unlink();report.symlink_to(root/'web')
                        response=client.get(f'/runs/{run_id}/report',headers=auth)
                        self.assertEqual(response.status_code,403)
                        self.assertNotIn('w'*40,response.text)
                        self.assertEqual(client.get(f'/runs/{run_id}/artifacts/ltmle_report.html',headers=auth).status_code,403)
                        report.unlink();report.write_text('<html>restored synthetic report</html>')
                    with mock.patch.dict(os.environ,{'EMULATRX_ENABLE_LTMLE':'0'}):
                        self.assertEqual(client.post(url,headers=auth,json={'protocol':p}).status_code,503)
                        self.assertEqual(client.get(f'/runs/{run_id}',headers=auth).status_code,503)
                        self.assertEqual(client.get(f'/runs/{run_id}/artifacts/ltmle_report.html',headers=auth).status_code,503)
                        disabled=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'get_tte_result_summary','arguments':{'run_id':run_id}}})
                        self.assertIn('LTMLE_DISABLED',disabled.text)

class LTMLEAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())

    def test_syn_l4_01_cluster_bootstrap_crosscheck(self):
        from emulatrx_tte.ltmle import run_ltmle
        p=copy.deepcopy(self.p);p['positivity_gate']={'max_cumulative_ipw':500.,'min_effective_sample_size':15.};p['bootstrap_iterations']=40
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pp=root/'p.json';pp.write_text(json.dumps(p));cohort=root/'c.csv'
            generate_synthetic_ltmle_cohort(pp,42,1500,cohort)
            result,_=run_ltmle(pp,cohort,root/'out')
            estimates_file=json.loads((root/'out'/'ltmle_estimates.json').read_text())
            diagnostics_file=json.loads((root/'out'/'ltmle_diagnostics.json').read_text())
            self.assertEqual(len(estimates_file['limitations']),3)
            self.assertEqual(estimates_file['limitations'],diagnostics_file['limitations'])
            for item in result['estimates'].values():
                self.assertIn('cluster_bootstrap_ci_95',item)
                self.assertTrue(.35<=item['se_ratio_eic_over_bootstrap']<=2.5)
                self.assertLess(abs(item['eic_mean']),1e-10)

    def test_syn_l4_02_contract_matrix(self):
        from jsonschema import Draft202012Validator
        schema=json.loads((ROOT/'schemas/tte-ltmle-v1.schema.json').read_text())
        cases=[]
        for val in (None,True,float('nan'),float('inf'),1.,501.):
            p=copy.deepcopy(self.p)
            if val is None:del p['positivity_gate']['max_cumulative_ipw']
            else:p['positivity_gate']['max_cumulative_ipw']=val
            cases.append((p,'MISSING_PRESPECIFIED_CUMULATIVE_IPW_BOUND'))
        for key in ('unknown','rows'):
            p=copy.deepcopy(self.p);p[key]=[];cases.append((p,'ROW_LEVEL_DATA_PROHIBITED' if key=='rows' else 'INVALID_LTMLE_PROTOCOL'))
        p=copy.deepcopy(self.p);p['interventions'][0]['threshold']=.5;cases.append((p,'INVALID_LTMLE_PROTOCOL'))
        p=copy.deepcopy(self.p);p['baseline_covariates'][0]['name']='Period';cases.append((p,'INVALID_LTMLE_PROTOCOL'))
        p=copy.deepcopy(self.p);p['time_varying_covariates'][0]['name']='BASELINE_RISK';cases.append((p,'INVALID_LTMLE_PROTOCOL'))
        p=copy.deepcopy(self.p);p['baseline_covariates'][0]['assessed_period_offset']=1;cases.append((p,'FUTURE_COVARIATE_PROHIBITED'))
        p=copy.deepcopy(self.p);p['interventions'][2]['covariate']='lead_biomarker';cases.append((p,'FUTURE_COVARIATE_PROHIBITED'))
        p=copy.deepcopy(self.p);p['title']='SYN-_ABC';cases.append((p,'ROW_LEVEL_DATA_PROHIBITED'))
        for p,code in cases:
            with self.subTest(code=code,p=p),self.assertRaises(ContractError) as cm:validate_ltmle_protocol(p)
            self.assertEqual(cm.exception.code,code)
            if code=='INVALID_LTMLE_PROTOCOL':self.assertTrue(list(Draft202012Validator(schema).iter_errors(p)) or p['baseline_covariates'][0]['name']=='Period' or p['time_varying_covariates'][0]['name']=='BASELINE_RISK')
        for location in ('baseline','time_varying','intervention'):
            for bad_name in ('','1bad','Period','subject_id','lead_biomarker','next_biomarker'):
                candidate=copy.deepcopy(self.p)
                if location=='baseline':candidate['baseline_covariates'][0]['name']=bad_name
                elif location=='time_varying':candidate['time_varying_covariates'][0]['name']=bad_name
                else:candidate['interventions'][2]['covariate']=bad_name
                with self.subTest(location=location,name=bad_name):
                    self.assertTrue(list(Draft202012Validator(schema).iter_errors(candidate)))
                    with self.assertRaises(ContractError):validate_ltmle_protocol(candidate)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'c.csv';head='subject_id,period,treatment,event,censored,baseline_risk,biomarker\n'
            for content,code in [('REAL-1,0,0,0,0,0,0\n','LTMLE_SYNTHETIC_ONLY'),('SYN-A,0,0,0,0,0,0\nSYN-A,1,0,0,0,1,0\n','INVALID_LTMLE_COHORT'),('SYN-A,1,0,0,0,0,0\n','INVALID_LTMLE_COHORT')]:
                path.write_text(head+content)
                with self.assertRaises(ContractError) as cm:read_ltmle_cohort(path,self.p)
                self.assertEqual(cm.exception.code,code)

    def test_syn_l4_01_oracle_and_deterministic_shuffle(self):
        from emulatrx_tte import gformula as gf
        import hashlib,random
        p=copy.deepcopy(self.p);p['outcome']['competing_event_codes']=[2];p['dgp_post_outcome_dropout_probability']=.05
        p['positivity_gate']={'max_cumulative_ipw':500.,'min_effective_sample_size':15.}
        gp={k:v for k,v in p.items() if k not in ('positivity_gate','dgp_post_outcome_dropout_probability')}
        oracle=gf.structural_oracle(gp,cases=250000)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pp=root/'p.json';pp.write_text(json.dumps(p));cohort=root/'c.csv'
            generate_synthetic_ltmle_cohort(pp,42,3000,cohort)
            data=read_ltmle_cohort(cohort,p);self.assertTrue(any(r['event']==2 for r in data))
            self.assertTrue(any(r['event']==0 and r['period']<2 for r in data))
            for model in ({},{'omit_nonlinear_or_time_varying_in_q':True},{'omit_lag_or_biomarker_in_g':True}):
                p['model_specification']=model
                result=analyze_ltmle(data,p,_compare=False)
                self.assertEqual(result['diagnostics']['gate_status'],'passed')
                for name,item in result['estimates'].items():
                    self.assertLessEqual(abs(item['risk']-oracle[name][-1]),.025)
                    self.assertLess(abs(item['eic_mean']),1e-10)
            p['model_specification']={'omit_nonlinear_or_time_varying_in_q':True,'omit_lag_or_biomarker_in_g':True}
            dual=analyze_ltmle(data,p,_compare=False)
            self.assertGreater(abs(dual['estimates']['never']['risk']-oracle['never'][-1]),.025)
            p['model_specification']={};pp.write_text(json.dumps(p))
            lines=cohort.read_text().splitlines();random.Random(710).shuffle(lines[1:])
            shuffled=root/'shuffled.csv';body=lines[1:];random.Random(710).shuffle(body);shuffled.write_text(lines[0]+'\n'+'\n'.join(body)+'\n')
            one=analyze_ltmle(read_ltmle_cohort(cohort,p),p,_compare=False)
            two=analyze_ltmle(read_ltmle_cohort(shuffled,p),p,_compare=False)
            self.assertEqual(hashlib.sha256(json.dumps(one,sort_keys=True).encode()).digest(),hashlib.sha256(json.dumps(two,sort_keys=True).encode()).digest())

class LTMLEGateAndSuppressionTests(unittest.TestCase):
    def test_syn_l4_03_blocked_artifacts_and_small_cells(self):
        from emulatrx_tte.ltmle import run_ltmle
        from emulatrx_preview.tte_runner import TTERunner
        from emulatrx_tte.gformula import SMALL_CELL
        p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pp=root/'p.json';pp.write_text(json.dumps(p))
            cohort=root/'c.csv';head='subject_id,period,treatment,event,censored,baseline_risk,biomarker\n'
            cohort.write_text(head+''.join(f'SYN-{i},{k},0,0,0,0,0.5\n' for i in range(20) for k in range(3)))
            out=root/'out'
            with self.assertRaises(GateBlockedError) as cm:run_ltmle(pp,cohort,out)
            self.assertEqual(cm.exception.code,'DYNAMIC_POSITIVITY_OR_CUMULATIVE_WEIGHT_BLOCKED')
            self.assertEqual({p.name for p in out.iterdir()},{'ltmle_diagnostics.json','ltmle_report.html'})
            diag=json.loads((out/'ltmle_diagnostics.json').read_text())
            self.assertEqual(diag['period_diagnostics']['n_unique_subjects'],SMALL_CELL)
            self.assertTrue(all(x==SMALL_CELL for v in diag['support_diagnostics'].values() for x in v['followers_per_period']))
            runner=TTERunner(root/'runs');result=runner.run_ltmle_synthetic(p,cohort_csv=cohort.read_text())
            self.assertIsNone(result['case_count'])
            self.assertEqual(result['gate_status'],'blocked')

    def test_syn_l4_03_pretruncation_weight_breach(self):
        p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())
        p['positivity_gate']['max_cumulative_ipw']=2.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pp=root/'p.json';pp.write_text(json.dumps(p));csvpath=root/'c.csv'
            generate_synthetic_ltmle_cohort(pp,42,1000,csvpath)
            result=analyze_ltmle(read_ltmle_cohort(csvpath,p),p)
            self.assertEqual(result['diagnostics']['error_code'],'DYNAMIC_POSITIVITY_OR_CUMULATIVE_WEIGHT_BLOCKED')
            self.assertIsNone(result['estimates'])
            self.assertGreater(max(v['max_observed_cumulative_ipw'] for v in result['diagnostics']['support_diagnostics'].values()),2.)

    def test_syn_l4_04_retention_and_synthetic_volume(self):
        from emulatrx_preview.tte_runner import TTERunner
        from emulatrx_preview.isolation_guard import verify_volume_blank_or_synthetic
        from emulatrx_preview.retention_dryrun import evaluate_retention_dryrun
        p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'runs';result=TTERunner(root).run_ltmle_synthetic(p,cases=500)
            self.assertEqual(result['kind'],'ltmle')
            verify_volume_blank_or_synthetic(root)
            self.assertEqual(evaluate_retention_dryrun(root,namespace='default')['status'],'ok')

    def test_syn_l4_04_materialize_rejects_any_symlinked_artifact(self):
        from emulatrx_preview.tte_runner import TTERunner
        p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())
        p['bootstrap_iterations']=40
        p['positivity_gate']['min_effective_sample_size']=15.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);runner=TTERunner(root/'runs')
            run=runner.run_ltmle_synthetic(p,cases=1500)
            self.assertEqual(run['gate_status'],'passed')
            run_dir=runner._path(run['run_id'])
            secret=root/'private.txt';secret.write_text('private sentinel')
            for name in ('ltmle_vs_gformula_cif.svg','ltmle_report.html','clinician_executive_dossier.html'):
                artifact=run_dir/name
                old=artifact.read_bytes() if artifact.exists() else None
                if old is not None:artifact.unlink()
                artifact.symlink_to(secret)
                with self.subTest(name=name),self.assertRaises(ContractError) as cm:runner.get(run['run_id'])
                self.assertEqual(cm.exception.code,'PATH_TRAVERSAL_BLOCKED')
                artifact.unlink()
                if old is not None:artifact.write_bytes(old)

    def test_syn_l4_04_integer_feasibility(self):
        from itertools import product
        from emulatrx_tte.gformula import SMALL_CELL, _followers
        from emulatrx_preview.tte_runner import TTERunner
        p0=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())

        def public_compatible(cells,diagnostics,case_count,regimes,target,value):
            periods=[(cells[0],cells[1]),(cells[2],cells[3])]
            n0=sum(periods[0]);n1=sum(periods[1])
            if not n0>=n1>=1:return False
            pd=diagnostics['period_diagnostics']
            if pd['n_unique_subjects']!=SMALL_CELL and pd['n_unique_subjects']!=n0:return False
            if pd['n_period_rows']!=SMALL_CELL and pd['n_period_rows']!=n0+n1:return False
            if case_count is not None and case_count!=n0:return False
            for k in range(2):
                for a in range(2):
                    published=pd['period_treatment_cells'][2*k+a]['count']
                    if published!=SMALL_CELL and published!=periods[k][a]:return False
            for regime in regimes:
                name=regime['id'];s=diagnostics['support_diagnostics'][name]
                action=1 if regime['type']=='always_treat' else 0
                if regime['type']=='threshold_dynamic':
                    action=int(.5>=regime['threshold']) if regime['operator']=='>=' else int(.5<=regime['threshold'])
                f0=periods[0][action]
                lower=max(0,f0+periods[1][action]-n0)
                upper=min(f0,periods[1][action])
                pub=s['followers_per_period']
                if pub[0]!=SMALL_CELL and pub[0]!=f0:return False
                if target==('follower',name,0) and f0!=value:return False
                feasible_f1=False
                for f1 in range(lower,upper+1):
                    if pub[1]!=SMALL_CELL and pub[1]!=f1:continue
                    if target==('follower',name,1) and f1!=value:continue
                    ess=s['min_period_ess']
                    if ess!=SMALL_CELL:
                        if ess==0 and min(f0,f1)!=0:continue
                        if ess>0 and min(f0,f1)<__import__('math').ceil(ess):continue
                    maximum=s['max_observed_cumulative_ipw']
                    if maximum!=SMALL_CELL:
                        if maximum==0 and max(f0,f1)!=0:continue
                        if isinstance(maximum,(int,float)) and maximum>=1 and max(f0,f1)<1:continue
                    feasible_f1=True;break
                if not feasible_f1:return False
            return True

        def feasible_values(diag,case_count,regimes,target):
            counts=[c['count'] for c in diag['period_diagnostics']['period_treatment_cells']]
            result=set()
            for value in range(5):
                domains=[]
                for j,published in enumerate(counts):
                    if published!=SMALL_CELL:domains.append((published,))
                    elif target==('cell',j//2,j%2):domains.append((value,))
                    else:domains.append(range(121))
                for cells in product(*domains):
                    if public_compatible(cells,diag,case_count,regimes,target,value):
                        result.add(value);break
            return result

        scenarios=[([(20,20),(40,0)],False), ([(40,0),(20,20)],False),
                   ([(96,4),(44,51)],True), ([(45,55),(97,3)],False)]
        for periods,via_runner in scenarios:
            p=copy.deepcopy(p0);p['followup_periods']=2
            if periods==[(45,55),(97,3)]:
                p['interventions']=[{'id':'never','type':'never_treat'},
                    {'id':'threshold','type':'threshold_dynamic','covariate':'biomarker','operator':'>=','threshold':.9}]
                p['reference_regime_id']='never'
            data=[{'subject_id':f'SYN-{j}','period':k,'treatment':int(j>=untreated),
                   'event':0,'censored':0,'baseline_risk':0.,'biomarker':.5}
                  for k,(untreated,treated) in enumerate(periods) for j in range(untreated+treated)]
            if via_runner:
                import csv
                with tempfile.TemporaryDirectory() as d:
                    root=Path(d);cohort=root/'c.csv'
                    with cohort.open('w',newline='') as f:
                        writer=csv.DictWriter(f,fieldnames=['subject_id','period','treatment','event','censored','baseline_risk','biomarker'])
                        writer.writeheader();writer.writerows(data)
                    runner=TTERunner(root/'runs');run=runner.run_ltmle_synthetic(p,cohort_csv=cohort.read_text())
                    status=json.loads((runner._path(run['run_id'])/'status.json').read_text())
                    diag=json.loads((runner._path(run['run_id'])/'ltmle_diagnostics.json').read_text())
                    case_count=status['case_count']
            else:
                diag=analyze_ltmle(data,p,bootstrap=False,_compare=False)['diagnostics']
                case_count=None
            if periods==[(45,55),(97,3)]:self.assertEqual(diag['gate_status'],'passed')
            for item in diag['support_diagnostics'].values():
                self.assertEqual(item['min_period_ess'], 'suppressed_small_cell')
                self.assertEqual(item['max_observed_cumulative_ipw'], 'suppressed_small_cell')
            for k,(untreated,treated) in enumerate(periods):
                for a,true_count in enumerate((untreated,treated)):
                    if true_count<5:
                        self.assertEqual(feasible_values(diag,case_count,p['interventions'],('cell',k,a)),set(range(5)))
            for regime in p['interventions']:
                true_followers=_followers(data,p,regime)
                for k,true_count in enumerate(true_followers):
                    if true_count<5:
                        self.assertEqual(feasible_values(diag,case_count,p['interventions'],('follower',regime['id'],k)),set(range(5)))

class LTMLECoverageTests(unittest.TestCase):
    def test_syn_l4_01_eic_coverage_r200(self):
        from emulatrx_tte import gformula as gf
        from emulatrx_tte.ltmle import calibrate_eic_coverage
        p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text())
        p['outcome']['competing_event_codes']=[2]
        p['dgp_post_outcome_dropout_probability']=.05
        p['positivity_gate']={'max_cumulative_ipw':500.,'min_effective_sample_size':15.}
        gp={k:v for k,v in p.items() if k not in ('positivity_gate','dgp_post_outcome_dropout_probability')}
        oracle=gf.structural_oracle(gp,cases=250000)['always'][-1]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'p.json';path.write_text(json.dumps(p))
            result=calibrate_eic_coverage(path,oracle,'always',cases=3000)
        self.assertEqual(result['usable_repetitions'],200)
        self.assertTrue(result['within_prespecified_range'],result)

class LTMLEPositiveSurfaceTests(unittest.TestCase):
    def test_syn_l4_04_passed_http_and_dossier(self):
        import base64,importlib,os
        from unittest import mock
        from starlette.testclient import TestClient
        p=json.loads((ROOT/'examples/tte_ltmle_v1.json').read_text());p['bootstrap_iterations']=40
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'web').write_text('w'*40);(root/'mcp').write_text('m'*40)
            env={'EMULATRX_RUNS_DIR':str(root/'runs'),'EMULATRX_WEB_PASSWORD_FILE':str(root/'web'),'EMULATRX_MCP_TOKEN_FILE':str(root/'mcp'),'EMULATRX_ALLOWED_HOSTS':'testserver','EMULATRX_CODE_COMMIT':'c'*40,'EMULATRX_CODE_DIRTY':'false'}
            with mock.patch.dict(os.environ,env):
                from emulatrx_preview import app
                service=importlib.reload(app)
                auth={'Authorization':'Basic '+base64.b64encode(('preview:'+'w'*40).encode()).decode()}
                with TestClient(service.app) as client:
                    response=client.post('/api/v1/tte/ltmle/run-synthetic',headers=auth,json={'protocol':p,'cases':3000})
                    self.assertEqual(response.status_code,200,response.text)
                    result=response.json();self.assertEqual(result['gate_status'],'passed')
                    run_id=result['run_id'];root_run=service.runner._path(run_id)
                    self.assertTrue((root_run/'ltmle_estimates.json').is_file())
                    self.assertTrue((root_run/'ltmle_vs_gformula_cif.svg').is_file())
                    dossier=client.get(f'/api/v1/tte/runs/{run_id}/executive-dossier?download=1',headers=auth)
                    self.assertEqual(dossier.status_code,200)
                    self.assertIn('attachment',dossier.headers['content-disposition'])
                    self.assertIn('不能单凭差值唯一归因',dossier.text)
                    from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                    verify_synthetic_run_dir(root_run)

if __name__=='__main__':unittest.main()
