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
        self.assertEqual(result['support_diagnostics']['always']['followers_per_period'],['suppressed_complementary']*3)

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
        self.assertEqual(diag['n_unique_subjects'],'suppressed_complementary')

class GFormulaMisspecificationTests(unittest.TestCase):
    def test_syn_l3_02_actual_misspecification_midperiod_only(self):
        from emulatrx_tte.gformula import generate_synthetic_gformula_cohort,read_gformula_cohort,analyze_gformula,run_gformula
        from emulatrx_tte._common import GateBlockedError
        p=copy.deepcopy(P);p.update(mc_size=2000,bootstrap_iterations=40,model_specification={'omit_time_varying_from_hazard':True})
        p['calibration_gate']['max_abs_natural_course_cif_residual']=.001
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);proto=d/'protocol.json';proto.write_text(json.dumps(p));cohort=d/'cohort.csv'
            generate_synthetic_gformula_cohort(proto,42,2000,cohort)
            result=analyze_gformula(read_gformula_cohort(cohort,p),p,bootstrap=False)
            self.assertEqual(result['error_code'],'NATURAL_COURSE_MISCALIBRATION_BLOCKED')
            self.assertGreater(result['natural_course'][1]['absolute_residual'],.001)
            self.assertLess(result['natural_course'][-1]['absolute_residual'],.001)
            with self.assertRaises(GateBlockedError):run_gformula(proto,cohort,d/'out')
            self.assertFalse((d/'out'/'gformula_estimates.json').exists())
            self.assertTrue((d/'out'/'gformula_report.html').exists())
