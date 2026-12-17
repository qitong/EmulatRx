"""Synthetic g-formula contract regressions."""
import copy
import os
import tempfile
import unittest
from pathlib import Path
from emulatrx_tte._common import ContractError
from emulatrx_tte.gformula import validate_gformula_protocol, read_gformula_cohort
import json

P=json.loads((Path(__file__).resolve().parents[1]/'examples/tte_gformula_v1.json').read_text())

class GFormulaContractTests(unittest.TestCase):
    def test_missing_calibration_and_embedded_identifier(self):
        for value in (None,0,.2,float('nan'),True):
            p=copy.deepcopy(P)
            if value is None: del p['calibration_gate']['max_abs_natural_course_cif_residual']
            else:p['calibration_gate']['max_abs_natural_course_cif_residual']=value
            with self.assertRaises(ContractError) as ctx:validate_gformula_protocol(p)
            self.assertEqual(ctx.exception.code,'MISSING_PRESPECIFIED_CALIBRATION_THRESHOLD')
        p=copy.deepcopy(P);p['title']='SYN-_ABC'
        with self.assertRaises(ContractError) as ctx:validate_gformula_protocol(p)
        self.assertEqual(ctx.exception.code,'ROW_LEVEL_DATA_PROHIBITED')

    def test_person_period_terminal_and_identity(self):
        head='Patient_ID,period,treatment,event,censored,baseline_risk,biomarker\n'
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'cohort.csv'
            for rows,code in [
                ('REAL-1,0,0,0,0,1,1\n','GFORMULA_SYNTHETIC_ONLY'),
                ('SYN-A,1,0,0,0,1,1\n','INVALID_GFORMULA_COHORT'),
                ('SYN-A,0,0,99,0,1,1\n','INVALID_GFORMULA_COHORT'),
                ('SYN-A,0,0,1,0,1,1\nSYN-A,1,0,0,0,1,1\n','INVALID_GFORMULA_COHORT')]:
                path.write_text(head+rows)
                with self.assertRaises(ContractError) as ctx:read_gformula_cohort(path,P)
                self.assertEqual(ctx.exception.code,code)
            for bad in ('subject_id,SUBJECT_ID,period,treatment,event,censored,baseline_risk,biomarker\nSYN-A,REAL-1,0,0,0,0,0,0\n','subject_id,period,treatment,event,censored,baseline_risk,biomarker\nSYN-A,0,0,0,0,0,0,EXTRA\n'):
                path.write_text(bad)
                with self.assertRaises(ContractError) as ctx:read_gformula_cohort(path,P)
                self.assertEqual(ctx.exception.code,'INVALID_GFORMULA_COHORT')

    def test_disabled(self):
        old=os.environ.get('EMULATRX_ENABLE_GFORMULA')
        try:
            os.environ['EMULATRX_ENABLE_GFORMULA']='0'
            with self.assertRaises(ContractError) as ctx:validate_gformula_protocol(P)
            self.assertEqual(ctx.exception.code,'GFORMULA_DISABLED')
        finally:
            if old is None:os.environ.pop('EMULATRX_ENABLE_GFORMULA',None)
            else:os.environ['EMULATRX_ENABLE_GFORMULA']=old

class GFormulaAcceptanceTests(unittest.TestCase):
    def _small_protocol(self):
        p=copy.deepcopy(P);p.update(mc_size=2000,bootstrap_iterations=40,max_extrapolated_trajectory_fraction=.1)
        return p

    def test_syn_l3_01_feedback_oracle_and_shuffle(self):
        from emulatrx_tte.gformula import generate_synthetic_gformula_cohort,run_gformula,structural_oracle
        import csv,hashlib
        p=self._small_protocol()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);proto=d/'protocol.json';proto.write_text(json.dumps(p));cohort=d/'cohort.csv'
            generate_synthetic_gformula_cohort(proto,42,2000,cohort)
            result,code=run_gformula(proto,cohort,d/'first')
            self.assertEqual(code,0,result.get('error_code'))
            self.assertEqual(len(result['natural_course']),p['followup_periods'])
            truth=structural_oracle(p,cases=200000)
            truth_rd=truth['always'][-1]-truth['never'][-1]
            ci=result['estimates']['always']['bootstrap_95_ci']['risk_difference']
            self.assertLessEqual(ci[0],truth_rd);self.assertGreaterEqual(ci[1],truth_rd)
            tier2=result['comparison_tiers']['tier_2_conventional_time_varying']['risk_difference']
            self.assertGreater(abs(tier2-truth_rd),abs(result['estimates']['always']['risk_difference']-truth_rd))
            with cohort.open() as f: reader=csv.reader(f);head=next(reader);rows=list(reader)
            rows.reverse();shuffled=d/'shuffled.csv'
            with shuffled.open('w',newline='') as f: writer=csv.writer(f,lineterminator='\n');writer.writerow(head);writer.writerows(rows)
            _,code=run_gformula(proto,shuffled,d/'second');self.assertEqual(code,0)
            for name in ('gformula_natural_course.json','gformula_estimates.json','gformula_cif_curves.svg','gformula_report.html'):
                self.assertEqual(hashlib.sha256((d/'first'/name).read_bytes()).digest(),hashlib.sha256((d/'second'/name).read_bytes()).digest(),name)

    def test_syn_l3_02_intermediate_calibration_blocks_estimates(self):
        from unittest.mock import patch
        from emulatrx_tte import gformula as gf
        p=self._small_protocol();p['calibration_gate']['max_abs_natural_course_cif_residual']=.01
        data=[{'subject_id':f'SYN-{i}','period':k,'treatment':i%2,'event':0,'censored':0,'baseline_risk':0.,'biomarker':.5} for i in range(20) for k in range(3)]
        with patch.object(gf,'_model',return_value=None),patch.object(gf,'_observed',return_value=([.1,.2,.3],[.1]*3)),patch.object(gf,'_simulate',return_value=([.1,.25,.3],1.,0.)):
            result=gf.analyze_gformula(data,p,bootstrap=False)
        self.assertEqual(result['error_code'],'NATURAL_COURSE_MISCALIBRATION_BLOCKED')
        self.assertIsNone(result['estimates']);self.assertEqual(result['natural_course'][2]['absolute_residual'],0)

    def test_syn_l3_03_zero_support_blocks_estimates(self):
        from unittest.mock import patch
        from emulatrx_tte import gformula as gf
        p=self._small_protocol();data=[{'subject_id':f'SYN-{i}','period':k,'treatment':0,'event':0,'censored':0,'baseline_risk':0.,'biomarker':.5} for i in range(20) for k in range(3)]
        with patch.object(gf,'_model',return_value=None),patch.object(gf,'_observed',return_value=([.1,.2,.3],[.1]*3)),patch.object(gf,'_simulate',return_value=([.1,.2,.3],1.,0.)):
            result=gf.analyze_gformula(data,p,bootstrap=False)
        self.assertEqual(result['error_code'],'DYNAMIC_POSITIVITY_OR_EXTRAPOLATION_BLOCKED')
        self.assertIsNone(result['estimates'])
        self.assertEqual(result['support_diagnostics']['always']['followers_per_period'],['suppressed_small_cell']*3)

class GFormulaHttpTests(unittest.TestCase):
    def test_syn_l3_04_http_scope_and_flag(self):
        import base64,importlib
        from unittest import mock
        from starlette.testclient import TestClient
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'web').write_text('w'*40);(root/'mcp').write_text('m'*40)
            env={'EMULATRX_RUNS_DIR':str(root/'runs'),'EMULATRX_WEB_PASSWORD_FILE':str(root/'web'),'EMULATRX_MCP_TOKEN_FILE':str(root/'mcp'),'EMULATRX_ALLOWED_HOSTS':'testserver','EMULATRX_CODE_COMMIT':'c'*40,'EMULATRX_CODE_DIRTY':'false'}
            with mock.patch.dict(os.environ,env):
                from emulatrx_preview import app
                service=importlib.reload(app)
                auth={'Authorization':'Basic '+base64.b64encode(('preview:'+'w'*40).encode()).decode()}
                with TestClient(service.app) as client:
                    endpoint='/api/v1/tte/gformula/run-synthetic'
                    bad=copy.deepcopy(P);bad['data_mode']='user_cohort'
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':bad}).status_code,403)
                    bad=copy.deepcopy(P);del bad['calibration_gate']['max_abs_natural_course_cif_residual']
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':bad}).status_code,422)
                    bad=copy.deepcopy(P);bad['title']='SYN-_ABC'
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':bad}).status_code,422)
                    bad_csv='Patient_ID,period,treatment,event,censored,baseline_risk,biomarker\nREAL-1,0,0,0,0,0,0\n'
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':P,'cohort_csv':bad_csv}).status_code,403)
                    p=copy.deepcopy(P);p.update(mc_size=2000,bootstrap_iterations=40)
                    result=client.post(endpoint,headers=auth,json={'protocol':p,'cases':150})
                    self.assertEqual(result.status_code,200,result.text);run_id=result.json()['run_id']
                    self.assertEqual(client.get(f'/runs/{run_id}',headers=auth).status_code,200)
                    self.assertEqual(client.get(f'/runs/{run_id}/report',headers=auth).status_code,200)
                    dossier=client.get(f'/api/v1/tte/runs/{run_id}/executive-dossier?download=1',headers=auth)
                    self.assertEqual(dossier.status_code,200)
                    self.assertIn('filename="clinician_executive_dossier.html"',dossier.headers.get('content-disposition',''))
                    from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                    verify_synthetic_run_dir(service.runner._path(run_id))
                    manifest=service.runner.artifact_manifest(run_id)
                    self.assertTrue(all(len(item['sha256'])==64 for item in manifest['artifacts']))
                    mcp_auth={'Authorization':'Bearer '+'m'*40,'Accept':'application/json, text/event-stream'}
                    summary=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':'get_tte_result_summary','arguments':{'run_id':run_id}}})
                    self.assertEqual(summary.status_code,200,summary.text)
                    self.assertIn('gformula',summary.text)
                    resources=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':2,'method':'resources/list','params':{}})
                    self.assertIn('emulatrx://schemas/tte-gformula-v1',resources.text)

                    with mock.patch.dict(os.environ,{'EMULATRX_ENABLE_GFORMULA':'0'}):
                        self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':p}).status_code,503)
                        self.assertEqual(client.get(f'/runs/{run_id}',headers=auth).status_code,503)
                        self.assertEqual(client.get(f'/runs/{run_id}/report',headers=auth).status_code,503)
                        self.assertEqual(client.get(f'/runs/{run_id}/artifacts/gformula_report.html',headers=auth).status_code,503)
                        disabled=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'get_tte_result_summary','arguments':{'run_id':run_id}}})
                        self.assertIn('GFORMULA_DISABLED',disabled.text)

class GFormulaGateMatrixTests(unittest.TestCase):
    def test_syn_l3_03_adherence_and_extrapolation(self):
        from unittest.mock import patch
        from emulatrx_tte import gformula as gf
        p=copy.deepcopy(P);p.update(mc_size=2000,bootstrap_iterations=40,max_extrapolated_trajectory_fraction=.05)
        data=[{'subject_id':f'SYN-{i}','period':k,'treatment':i%2,'event':0,'censored':0,'baseline_risk':0.,'biomarker':.5} for i in range(100) for k in range(3)]
        for adherence,extrap in [(0.001,0.),(1.,.06)]:
            with patch.object(gf,'_model',return_value=None),patch.object(gf,'_observed',return_value=([.1,.2,.3],[.1]*3)),patch.object(gf,'_simulate',side_effect=[([.1,.2,.3],1.,0.),([.1,.2,.3],adherence,extrap)]):
                result=gf.analyze_gformula(data,p,bootstrap=False)
            self.assertEqual(result['error_code'],'DYNAMIC_POSITIVITY_OR_EXTRAPOLATION_BLOCKED')
            self.assertIsNone(result['estimates'])

    def test_syn_l3_03_dynamic_history_stratum_zero(self):
        from emulatrx_tte.gformula import _dynamic_zero_support
        g=P['interventions'][2]
        rows=[]
        for k in range(3):
            rows += [{'period':k,'biomarker':1.,'treatment':0} for _ in range(12)]
            rows += [{'period':k,'biomarker':0.,'treatment':0} for _ in range(12)]
        self.assertTrue(_dynamic_zero_support(rows,P,g))

    def test_syn_l3_04_future_and_small_cell(self):
        from emulatrx_tte.gformula import _period_diagnostics
        p=copy.deepcopy(P);p['baseline_covariates'][0]['assessed_period_offset']=float('-inf')
        with self.assertRaises(ContractError) as ctx:validate_gformula_protocol(p)
        self.assertEqual(ctx.exception.code,'FUTURE_COVARIATE_PROHIBITED')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'c.csv';path.write_text('subject_id,period,treatment,event,censored,baseline_risk,biomarker,biomarker__assessed_period_offset\nSYN-A,0,0,0,0,0,0,-inf\n')
            with self.assertRaises(ContractError) as ctx:read_gformula_cohort(path,P)
            self.assertEqual(ctx.exception.code,'FUTURE_COVARIATE_PROHIBITED')
        data=[{'subject_id':f'SYN-{i}','period':0,'treatment':int(i<3)} for i in range(20)]
        diag=_period_diagnostics(data,P)
        cells=diag['period_treatment_cells'];hidden=[c for c in cells if isinstance(c['count'],str)]
        self.assertGreaterEqual(len(hidden),2)
        self.assertEqual(diag['n_unique_subjects'],'suppressed_small_cell')

class GFormulaMisspecificationTests(unittest.TestCase):
    def test_syn_l3_02_actual_misspecification_midperiod_only(self):
        from emulatrx_tte.gformula import generate_synthetic_gformula_cohort,read_gformula_cohort,analyze_gformula,run_gformula
        from emulatrx_tte._common import GateBlockedError
        p=copy.deepcopy(P);p.update(mc_size=2000,bootstrap_iterations=40,model_specification={'omit_time_varying_from_hazard':True})
        p['calibration_gate']['max_abs_natural_course_cif_residual']=.0001
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);proto=d/'protocol.json';proto.write_text(json.dumps(p));cohort=d/'cohort.csv'
            generate_synthetic_gformula_cohort(proto,42,2000,cohort)
            result=analyze_gformula(read_gformula_cohort(cohort,p),p,bootstrap=False)
            self.assertEqual(result['error_code'],'NATURAL_COURSE_MISCALIBRATION_BLOCKED')
            self.assertGreater(result['natural_course'][0]['absolute_residual'],.0001)
            self.assertLess(result['natural_course'][-1]['absolute_residual'],.0001)
            with self.assertRaises(GateBlockedError):run_gformula(proto,cohort,d/'out')
            self.assertFalse((d/'out'/'gformula_estimates.json').exists())
            self.assertTrue((d/'out'/'gformula_report.html').exists())

class GFormulaAuditRegressionTests(unittest.TestCase):
    def _cohort(self,p,cases=5000):
        from emulatrx_tte.gformula import generate_synthetic_gformula_cohort,read_gformula_cohort
        temp=tempfile.TemporaryDirectory();root=Path(temp.name);proto=root/'p.json';proto.write_text(json.dumps(p));path=root/'c.csv'
        generate_synthetic_gformula_cohort(proto,42,cases,path)
        return temp,read_gformula_cohort(path,p)

    def test_b1_joint_multinomial_competing_risks(self):
        from emulatrx_tte.gformula import analyze_gformula,structural_oracle,_model
        p=copy.deepcopy(P);p['outcome']['competing_event_codes']=[2];p.update(mc_size=4000,bootstrap_iterations=40,max_extrapolated_trajectory_fraction=.1,dgp_censoring_probability=0)
        temp,data=self._cohort(p)
        try:
            fitted=_model(data,p)[2]
            self.assertEqual(set(fitted),{1,2})
            result=analyze_gformula(data,p,bootstrap=False);self.assertEqual(result['gate_status'],'passed',result.get('error_code'))
            self.assertTrue(all(x['standardized_residual']<2 for x in result['natural_course']))
            oracle=structural_oracle(p)
            self.assertAlmostEqual(result['estimates']['always']['risk_difference'],oracle['always'][-1]-oracle['never'][-1],delta=.03)
        finally:temp.cleanup()

    def test_b2_two_stage_ipcw_censoring_and_se(self):
        from emulatrx_tte.gformula import analyze_gformula,structural_oracle,_observed
        p=copy.deepcopy(P);p.update(mc_size=4000,bootstrap_iterations=40,max_extrapolated_trajectory_fraction=.1)
        temp,original=self._cohort(p,cases=6000)
        try:
            by={}
            for row in original:by.setdefault(row['subject_id'],[]).append(row)
            true_rd=structural_oracle(p)['always'][-1]-structural_oracle(p)['never'][-1]
            for mode in ('between','within'):
                rng=__import__('numpy').random.default_rng(9);data=[]
                for trajectory in by.values():
                    for original_row in trajectory:
                        row=dict(original_row);high=row['biomarker']>.5 and row['treatment']==0
                        if mode=='within' and rng.random()<(.45 if high else .25):
                            row['censored']=1;row['event']=0;data.append(row);break
                        data.append(row)
                        if mode=='between' and row['event']==0 and row['censored']==0 and rng.random()<(.35 if high else .05):break
                result=analyze_gformula(data,p,bootstrap=False)
                self.assertEqual(result['gate_status'],'passed',(mode,result.get('error_code')))
                self.assertLess(abs(result['estimates']['always']['risk_difference']-true_rd),.05)
                self.assertTrue(all(x['standardized_residual']<3 for x in result['natural_course']))
            simple=[]
            for i in range(100):
                row={'subject_id':f'SYN-{i}','period':0,'treatment':0,'event':int(i<20),'censored':0,'baseline_risk':0.,'biomarker':0.};simple.append(row)
                if not row['event']:simple.append(dict(row,period=1,event=int(i<28)))
            pp=copy.deepcopy(p);pp['followup_periods']=2
            curve,se=_observed(simple,pp)
            self.assertAlmostEqual(curve[-1],.28)
            self.assertAlmostEqual(se[-1],(.28*.72/100)**.5,places=10)
        finally:temp.cleanup()

    def test_b3_lag_two_multiple_covariates(self):
        from emulatrx_tte.gformula import analyze_gformula,structural_oracle
        p=copy.deepcopy(P);p['followup_periods']=4;p['time_varying_covariates'][0]['lag_order']=2
        p['time_varying_covariates'].append({'name':'second_marker','kind':'binary','lag_order':2})
        p.update(mc_size=4000,bootstrap_iterations=40,max_extrapolated_trajectory_fraction=.1)
        temp,data=self._cohort(p,cases=6000)
        try:
            result=analyze_gformula(data,p,bootstrap=False);self.assertEqual(result['gate_status'],'passed',result.get('error_code'))
            oracle=structural_oracle(p)
            self.assertAlmostEqual(result['estimates']['always']['risk_difference'],oracle['always'][-1]-oracle['never'][-1],delta=.035)
        finally:temp.cleanup()

    def test_b5_symlink_artifact_containment(self):
        from emulatrx_preview.tte_runner import TTERunner
        p=copy.deepcopy(P);p.update(mc_size=2000,bootstrap_iterations=40)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);runner=TTERunner(root/'runs');status=runner.run_gformula_synthetic(p,cases=500)
            artifact=runner._path(status['run_id'])/'gformula_natural_course.json';outside=root/'outside_secret.json';outside.write_text('{"outside_secret":true}')
            artifact.unlink();artifact.symlink_to(outside)
            self.assertNotIn('gformula_natural_course.json',runner.artifacts(status['run_id']))
            with self.assertRaises(ContractError):runner.get(status['run_id'])
            self.assertEqual(outside.read_text(),'{"outside_secret":true}')

    def test_b6_schema_protocol_and_cohort_parity(self):
        import jsonschema
        from emulatrx_tte.gformula import read_gformula_cohort
        schema=json.loads((Path(__file__).resolve().parents[1]/'schemas/tte-gformula-v1.schema.json').read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        for mutation in ({'unknown':1},{'outcome':{'competing_event_codes':[],'extra':1}},
                         {'interventions':[{'id':'bad','type':'threshold_dynamic'},P['interventions'][1]]},
                         {'time_varying_covariates':[{'name':'event','kind':'continuous'}]},
                         {'baseline_covariates':[{'name':'biomarker','assessed_period_offset':0}]}):
            p=copy.deepcopy(P);p.update(mutation)
            with self.assertRaises(ContractError) as ctx:validate_gformula_protocol(p)
            self.assertEqual(ctx.exception.code,'INVALID_GFORMULA_PROTOCOL')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'c.csv';path.write_text('subject_id,Patient_ID,period,treatment,event,censored,baseline_risk,biomarker\nSYN-A,SYN-B,0,0,0,0,1,1\n')
            with self.assertRaises(ContractError) as ctx:read_gformula_cohort(path,P)
            self.assertEqual(ctx.exception.code,'INVALID_GFORMULA_COHORT')
            path.write_text('subject_id,period,treatment,event,censored,baseline_risk,biomarker\nSYN-A,0,0,0,0,1,1\nSYN-A,1,0,0,0,2,1\n')
            with self.assertRaises(ContractError) as ctx:read_gformula_cohort(path,P)
            self.assertEqual(ctx.exception.code,'INVALID_GFORMULA_COHORT')

    def test_nb1_example_mc_size_invariance(self):
        from emulatrx_tte.gformula import analyze_gformula
        for size in (2000,50000):
            p=copy.deepcopy(P);p.update(mc_size=size,bootstrap_iterations=40,max_extrapolated_trajectory_fraction=.05)
            temp,data=self._cohort(p,cases=500)
            try:self.assertEqual(analyze_gformula(data,p,bootstrap=False)['gate_status'],'passed')
            finally:temp.cleanup()

class GFormulaSuppressionProofTests(unittest.TestCase):
    def test_b4_runwide_suppression_and_feasible_tables(self):
        from emulatrx_tte.gformula import _period_diagnostics,analyze_gformula,SMALL_CELL
        from emulatrx_preview.tte_runner import TTERunner
        from unittest.mock import patch
        p=copy.deepcopy(P);p['followup_periods']=2;p.update(mc_size=2000,bootstrap_iterations=40)
        for periods,known_companion in [([(20,20),(40,0)],35), ([(96,4),(44,51)],96), ([(45,55),(97,3)],90)]:
            data=[]
            for k,(untreated,treated) in enumerate(periods):
                for j in range(untreated+treated):data.append({'subject_id':f'SYN-{j}','period':k,'treatment':int(j>=untreated)})
            diag=_period_diagnostics(data,p)
            self.assertEqual(diag['n_unique_subjects'],SMALL_CELL)
            self.assertEqual(diag['n_period_rows'],SMALL_CELL)
            for k,(untreated,treated) in enumerate(periods):
                if min(untreated,treated)<5:
                    self.assertEqual([c['count'] for c in diag['period_treatment_cells'] if c['period']==k],[SMALL_CELL,SMALL_CELL])
            feasible=[x for x in range(5) if (known_companion+x<=40 if periods[0]==(20,20) else (known_companion+x>=95 if periods[0]==(96,4) else known_companion+x<=100))]
            self.assertEqual(len(feasible),5)
        # A passed estimator must not recover a period-0 cell through published followers.
        rows=[]
        for k,counts in enumerate(((45,55),(97,3))):
            for j in range(sum(counts)):
                rows.append({'subject_id':f'SYN-{j}','period':k,'treatment':int(j>=counts[0]),'event':0,'censored':0,'baseline_risk':0.,'biomarker':.5})
        from emulatrx_tte import gformula as gf
        with patch.object(gf,'_model',return_value=None),patch.object(gf,'_observed',return_value=([.1,.2],[.1,.1])),patch.object(gf,'_simulate',return_value=([.1,.2],1.,0.)),patch.object(gf,'_followers',return_value=[20,20]),patch.object(gf,'_dynamic_zero_support',return_value=False):
            result=analyze_gformula(rows,p,bootstrap=False)
        self.assertEqual(result['gate_status'],'passed')
        self.assertTrue(all(x==SMALL_CELL for reg in result['estimates'].values() for x in reg['followers_per_period']))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p['followup_periods']=3
            csv='subject_id,period,treatment,event,censored,baseline_risk,biomarker\n'
            for i in range(100):csv+=f'SYN-{i},0,{int(i>=96)},{int(i<5)},0,0,{i/100}\n'
            for j,i in enumerate(range(5,100)):csv+=f'SYN-{i},1,{int(j>=44)},0,0,0,{i/100}\n'
            runner=TTERunner(root/'runs');status=runner.run_gformula_synthetic(p,cases=100,cohort_csv=csv)
            stored=json.loads((runner._path(status['run_id'])/'status.json').read_text())
            self.assertIsNone(stored['case_count'])
            summary=runner.get(status['run_id'])
            self.assertEqual(summary['diagnostics']['period_diagnostics']['n_unique_subjects'],SMALL_CELL)

class GFormulaReportTests(unittest.TestCase):
    def test_nb3_structured_report_and_blocked_omission(self):
        from emulatrx_tte.gformula import generate_synthetic_gformula_cohort,run_gformula
        from emulatrx_tte._common import GateBlockedError
        p=copy.deepcopy(P);p.update(mc_size=2000,bootstrap_iterations=40)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);protocol=root/'p.json';protocol.write_text(json.dumps(p));cohort=root/'c.csv'
            generate_synthetic_gformula_cohort(protocol,42,500,cohort)
            result,code=run_gformula(protocol,cohort,root/'passed');self.assertEqual(code,0)
            report=(root/'passed'/'gformula_report.html').read_text()
            for token in ('门禁 1','门禁 2','临床三阶对比','<svg','g-null','仅用于完全合成数据'):
                self.assertIn(token,report)
            p['calibration_gate']['max_abs_natural_course_cif_residual']=1e-6
            protocol.write_text(json.dumps(p))
            with self.assertRaises(GateBlockedError):run_gformula(protocol,cohort,root/'blocked')
            blocked=(root/'blocked'/'gformula_report.html').read_text()
            self.assertIn('双门禁阻断',blocked)
            self.assertNotIn('第三阶',blocked)
            self.assertNotIn('<svg',blocked)
            self.assertFalse((root/'blocked'/'gformula_estimates.json').exists())
