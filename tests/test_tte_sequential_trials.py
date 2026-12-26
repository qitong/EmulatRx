"""Synthetic-only sequential contract and reproducibility checks."""
import csv
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from unittest import mock
import base64
import importlib
import itertools
import os
import subprocess
import sys
import numpy as np

from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError, GateBlockedError
from emulatrx_tte.sequential_trials import _check_ipcw_probability, _check_pre_truncation_weights, _estimate, _period_diagnostics, _safe_public, _visit_diagnostics, evaluate_sequential_coverage_mc, read_person_period, run_sequential, sequential_synthetic_truth_rd, subject_block_bootstrap, synth_sequential, validate_sequential_protocol

ROOT=Path(__file__).resolve().parents[1]
BASE=json.loads((ROOT/'examples/tte_sequential_v1.json').read_text())

class SequentialTrialsTest(unittest.TestCase):
    def test_disabled_switch(self):
        with patch.dict('os.environ', {'EMULATRX_ENABLE_SEQUENTIAL_TRIALS':'0'}):
            with self.assertRaises(ContractError) as cm: validate_sequential_protocol(BASE)
        self.assertEqual(cm.exception.code,'SEQUENTIAL_TRIALS_DISABLED')
        env={**os.environ,'EMULATRX_ENABLE_SEQUENTIAL_TRIALS':'0'}
        proc=subprocess.run([sys.executable,'-m','emulatrx_tte','validate-sequential-protocol','--protocol',str(ROOT/'examples/tte_sequential_v1.json')],cwd=ROOT,env=env,capture_output=True,text=True)
        self.assertEqual(proc.returncode,2)
        self.assertIn('SEQUENTIAL_TRIALS_DISABLED',proc.stderr)

    def test_protocol_gates(self):
        schema=json.loads((ROOT/'schemas/tte-sequential-v1.schema.json').read_text())
        self.assertFalse(schema['additionalProperties'])
        self.assertIn('period_eligibility',schema['properties'])
        self.assertIn('weight_truncation_cap',schema['properties'])
        self.assertEqual(schema['then']['properties']['outcome']['required'],['max_visit_rate_ratio'])
        with self.assertRaises(ContractError): evaluate_sequential_coverage_mc(BASE,mc_replications=199)
        p=json.loads(json.dumps(BASE));p['outcome'].pop('surveillance_dependency')
        with self.assertRaises(ContractError) as cm: validate_sequential_protocol(p)
        self.assertEqual(cm.exception.code,'MISSING_PRESPECIFIED_SURVEILLANCE_GATE')
        p['outcome']['surveillance_dependency']='visit_detected_asymptomatic'
        with self.assertRaises(ContractError): validate_sequential_protocol(p)
        p['outcome']['max_visit_rate_ratio']=1.5
        validate_sequential_protocol(p)
        p['covariates']['baseline_risk']['assessed_period_offset']=float('-inf')
        with self.assertRaises(ContractError) as cm: validate_sequential_protocol(p)
        self.assertEqual(cm.exception.code,'FUTURE_COVARIATE_IN_ELIGIBILITY')
        p=json.loads(json.dumps(BASE));p['weight_truncation_cap']=21.
        with self.assertRaises(ContractError) as cm:validate_sequential_protocol(p)
        self.assertEqual(cm.exception.code,'INVALID_SEQUENTIAL_PROTOCOL')

    def test_synthetic_id_and_row_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);protocol=p/'protocol.json';protocol.write_text(json.dumps(BASE))
            source=p/'source.csv';synth_sequential(protocol,42,400,source)
            with source.open() as f:
                rows=list(csv.DictReader(f))
            headers=list(rows[0])
            random.Random(81).shuffle(rows)
            shuffled=p/'shuffled.csv'
            with shuffled.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)
            result1=run_sequential(protocol,source,p/'out1')
            result2=run_sequential(protocol,shuffled,p/'out2')
            self.assertEqual(result1,result2)
            for name in ('sequential_diagnostics.json','sequential_estimates.json','sequential_cif_comparison.svg','sequential_report.html'):
                self.assertEqual(hashlib.sha256((p/'out1'/name).read_bytes()).digest(),hashlib.sha256((p/'out2'/name).read_bytes()).digest())
            rows[0]['subject_id']='PATIENT-1'
            with shuffled.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)
            with self.assertRaises(ContractError) as cm: read_person_period(shuffled,BASE)
            self.assertEqual(cm.exception.code,'SEQUENTIAL_TRIALS_SYNTHETIC_ONLY')

    def test_leak_scanner_and_sparse_mask(self):
        for token in ('SYN-ABC','SYN-_ABC','SYN--ABC','SYN-*ABC'):
            with self.assertRaises(ContractError): _safe_public({'note':token})
        with self.assertRaises(ContractError): _safe_public({'raw_records':[]})
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);proto=p/'p.json';proto.write_text(json.dumps(BASE))
            cohort=p/'c.csv';synth_sequential(proto,42,400,cohort)
            with cohort.open() as f: rows=list(csv.DictReader(f))
            headers=list(rows[0]);eligible=[];seen_treated=set()
            for row in rows:
                if row['period']=='11' and row['subject_id'] not in seen_treated:
                    eligible.append(row)
                if row['treatment']=='1': seen_treated.add(row['subject_id'])
            for j,row in enumerate(eligible): row['treatment']='1' if j<4 else '0'
            with cohort.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)
            result=run_sequential(proto,cohort,p/'out')
            for cell in result['period_diagnostics']:
                if cell['count']=='<5': self.assertIsNone(cell['ess'])
            self.assertTrue(any(cell['count']=='<5' for cell in result['period_diagnostics']))
            hidden=[c for c in result['period_diagnostics'] if not isinstance(c['count'],int)]
            self.assertGreaterEqual(len(hidden),2)
            if isinstance(result['n_person_trials'],int):
                self.assertGreaterEqual(result['n_person_trials']-sum(c['count'] for c in result['period_diagnostics'] if isinstance(c['count'],int)),5)

    def test_protocol_public_scan_and_malformed_histories(self):
        for field,value in (('title','SYN-_ABC'),('title','SYN--ABC'),('title','SYN-ABC'),('title','SIM-9'),('raw_records',[])):
            p=json.loads(json.dumps(BASE));p[field]=value
            with self.subTest(field=field,value=value), self.assertRaises(ContractError) as cm:
                validate_sequential_protocol(p)
            self.assertEqual(cm.exception.code,'ROW_LEVEL_DATA_PROHIBITED')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);protocol=root/'protocol.json';protocol.write_text(json.dumps(BASE))
            cohort=root/'cohort.csv';synth_sequential(protocol,42,100,cohort)
            with cohort.open() as f: source=list(csv.DictReader(f))
            headers=list(source[0]);sid=source[0]['subject_id']
            cases={
                'missing_origin':[r for r in source if not (r['subject_id']==sid and r['period']=='0')],
                'undeclared_event':[dict(r,event='99') if r is source[0] else r for r in source],
                'simultaneous':[dict(r,event='1',censored='1') if r is source[0] else r for r in source],
                'post_terminal':[dict(r,event='1') if r is source[0] else r for r in source],
            }
            for label,records in cases.items():
                with self.subTest(label=label):
                    with cohort.open('w',newline='') as f:
                        writer=csv.DictWriter(f,fieldnames=headers);writer.writeheader();writer.writerows(records)
                    with self.assertRaises(ContractError) as cm: read_person_period(cohort,BASE)
                    self.assertEqual(cm.exception.code,'INVALID_SEQUENTIAL_COHORT')
            bad=json.loads(json.dumps(BASE));bad['title']='SYN-_ABC';protocol.write_text(json.dumps(bad))
            with self.assertRaises(ContractError):run_sequential(protocol,cohort,root/'out')
            self.assertFalse((root/'out').exists())

    def test_raw_ipcw_positivity_and_soft_tail_gate(self):
        rng=np.random.default_rng(21)
        heavy=np.concatenate((rng.uniform(.8,1.2,850),rng.uniform(40,49.9,150)))
        p={**BASE,'max_pre_truncation_stabilized_weight':50.,'weight_truncation_cap':10.,'max_clipped_fraction':.02}
        with self.assertRaises(GateBlockedError) as cm: _check_pre_truncation_weights(heavy,p)
        self.assertEqual(cm.exception.code,'WEIGHT_EXPLOSION_BLOCKED')
        with self.assertRaises(GateBlockedError) as cm: _check_ipcw_probability(np.array([1e-6]),1e-4)
        self.assertEqual(cm.exception.code,'SEQUENTIAL_POSITIVITY_VIOLATION')
        with self.assertRaises(GateBlockedError) as cm: _check_pre_truncation_weights(np.array([500.]),BASE)
        self.assertEqual(cm.exception.code,'WEIGHT_EXPLOSION_BLOCKED')
        tiny={**BASE,'enrollment_periods':2}
        cells,total=_period_diagnostics([],np.array([0,1]),np.array([0,0]),np.array([1.,1.]),tiny)
        self.assertEqual(total,'suppressed_complementary')
        self.assertTrue(all(c['ess'] is None for c in cells))
        visit_protocol={**BASE,'trial_followup_periods':2}
        visit_rows=[{'visit':1},{'visit':1},{'visit':1},{'visit':0}]
        visit_diag,overall=_visit_diagnostics(visit_rows,np.array([0,1,0,1]),np.array([0,1]),np.array([0,0,1,1]),np.ones(4),visit_protocol)
        self.assertEqual(overall,2.)
        self.assertEqual(visit_diag['zero_or_missing_visit_periods'],[1])
        self.assertFalse(visit_diag['overall_unidentifiable'])

    def test_complementary_suppression_has_multiple_feasible_sparse_values(self):
        tables=(
            {(0,0):100,(0,1):9,(1,0):90,(1,1):5,(2,0):80,(2,1):1},
            {(0,0):5,(0,1):5,(1,0):5,(1,1):5,(2,0):5,(2,1):1},
            {(0,0):80,(0,1):6,(1,0):70,(1,1):4,(2,0):60,(2,1):4},
            {(0,0):5,(0,1):5,(1,0):5,(1,1):5,(2,0):5,(2,1):0},
        )
        for counts in tables:
            with self.subTest(counts=counts):
                arms=np.array([a for (m,a),count in sorted(counts.items()) for _ in range(count)])
                periods=np.array([m for (m,a),count in sorted(counts.items()) for _ in range(count)])
                cells,total=_period_diagnostics([],arms,periods,np.ones(len(arms)),{'enrollment_periods':3})
                primary=[c for c in cells if c['count']=='<5']
                companions=[c for c in cells if c['count']=='suppressed_complementary']
                self.assertTrue(primary)
                if not isinstance(total,int):
                    self.assertEqual(total,'suppressed_complementary')
                    continue
                self.assertTrue(companions)
                hidden_sum=total-sum(c['count'] for c in cells if isinstance(c['count'],int))
                self.assertGreaterEqual(hidden_sum,len(primary)+5*len(companions)+1)
                lower=0 if any(count==0 for count in counts.values()) else 1
                feasible=[set() for _ in primary]
                for assignment in itertools.product(range(lower,5),repeat=len(primary)):
                    if hidden_sum-sum(assignment)>=5*len(companions):
                        for j,value in enumerate(assignment):feasible[j].add(value)
                self.assertTrue(all(len(values)>=2 for values in feasible))

    def test_period_zero_companion_suppresses_subject_total_in_passed_and_blocked_outputs(self):
        protocol={**BASE,'enrollment_periods':3,'trial_followup_periods':2}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'cohort.csv';proto=root/'protocol.json';records=[]
            for i in range(400):
                for period in range(4):
                    event=int((period==0 and 100<=i<110) or (period==1 and 200<=i<205)
                              or (period==2 and 250<=i<255) or (period==3 and 300<=i<310))
                    treatment=int(i<35 or (35<=i<75 and period>=1) or (75<=i<78 and period>=2))
                    records.append({'subject_id':f'SYN-{i:06d}','period':period,'treatment':treatment,
                                    'event':event,'censored':0,'visit_observed':1,'baseline_risk':float(i%2)*2-1})
                    if event:break
            with source.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
            proto.write_text(json.dumps(protocol))
            result=run_sequential(proto,source,root/'passed')
            self.assertEqual(result['n_unique_subjects'],'suppressed_complementary')
            self.assertEqual(result['period_diagnostics'][1]['count'],'suppressed_complementary')
            self.assertEqual(result['period_diagnostics'][-1]['count'],'<5')
            for name in ('sequential_diagnostics.json','sequential_estimates.json'):
                output=json.loads((root/'passed'/name).read_text())
                self.assertEqual(output['n_unique_subjects'],'suppressed_complementary')
            single=result['comparison_tiers']['tier_1']['single_origin_m0']
            self.assertFalse(any(key.startswith('n_') or key in ('subjects','patients','rows') for key in single))
            blocked_protocol={**protocol,'min_cluster_ess_per_arm':500.}
            proto.write_text(json.dumps(blocked_protocol))
            with self.assertRaises(GateBlockedError):run_sequential(proto,source,root/'blocked')
            blocked=json.loads((root/'blocked'/'sequential_diagnostics.json').read_text())
            self.assertEqual(blocked['n_unique_subjects'],'suppressed_complementary')
            self.assertEqual(blocked['period_diagnostics'][1]['count'],'suppressed_complementary')

    def test_time_varying_strict_null_per_protocol_and_bootstrap(self):
        from scipy.special import expit
        p={**BASE,'enrollment_periods':4,'trial_followup_periods':4,'estimand':'per_protocol',
           'covariates':{'tv_severity':{'assessed_period_offset':0}},'positivity_epsilon':1e-5,
           'max_pre_truncation_stabilized_weight':50.,'weight_truncation_cap':50.}
        rng=np.random.default_rng(211);rows=[]
        for i in range(1500):
            previous=0.;treated=0
            for t in range(7):
                # Bounded innovations preserve overlap for the prespecified positivity gate.
                severity=.3*previous+1.8*rng.uniform(-.5,.5);previous=severity
                if not treated: treated=int(rng.random()<(.5 if t==0 else expit(-.3+2.2*severity)))
                event=int(rng.random()<expit(-2.6+1.5*severity))
                censored=int(event==0 and rng.random()<expit(-3+.7*severity))
                rows.append({'subject_id':f'SYN-{i:06d}','period':t,'treatment':treated,'event':event,
                             'censored':censored,'visit_observed':1,'tv_severity':severity})
                if event or censored:break
        result=_estimate(rows,p,tiers=False)
        self.assertLess(abs(result['risk_difference']),.05)
        self.assertLessEqual(result['risk_difference_ci95'][0],0.)
        self.assertGreaterEqual(result['risk_difference_ci95'][1],0.)
        boot=subject_block_bootstrap(rows,p,replications=30,seed=11)
        self.assertLess(abs(boot['bootstrap_se_rd']/result['clustered_sandwich_se_rd']-1),.25)

    def test_future_sidecars_and_all_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);proto=p/'p.json';proto.write_text(json.dumps(BASE))
            source=p/'c.csv';synth_sequential(proto,42,100,source)
            with source.open() as f: rows=list(csv.DictReader(f))
            headers=list(rows[0]);headers += ['Patient_ID','baseline_risk__assessed_period_offset']
            for row in rows:
                row['Patient_ID']=row['subject_id'];row['baseline_risk__assessed_period_offset']='-inf'
            def write():
                with source.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)
            write()
            with self.assertRaises(ContractError) as cm: read_person_period(source,BASE)
            self.assertEqual(cm.exception.code,'FUTURE_COVARIATE_IN_ELIGIBILITY')
            for row in rows:
                row['baseline_risk__assessed_period_offset']='0';row['Patient_ID']='not-synthetic'
            write()
            with self.assertRaises(ContractError) as cm: read_person_period(source,BASE)
            self.assertEqual(cm.exception.code,'SEQUENTIAL_TRIALS_SYNTHETIC_ONLY')

    def test_http_scope_a_and_feature_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'web').write_text('w'*40);(root/'mcp').write_text('m'*40)
            env={'EMULATRX_RUNS_DIR':str(root/'runs'),'EMULATRX_WEB_PASSWORD_FILE':str(root/'web'),'EMULATRX_MCP_TOKEN_FILE':str(root/'mcp'),'EMULATRX_ALLOWED_HOSTS':'testserver','EMULATRX_CODE_COMMIT':'c'*40,'EMULATRX_CODE_DIRTY':'false'}
            with mock.patch.dict(os.environ,env):
                from emulatrx_preview import app
                service=importlib.reload(app)
                auth={'Authorization':'Basic '+base64.b64encode(('preview:'+'w'*40).encode()).decode()}
                with TestClient(service.app) as client:
                    endpoint='/api/v1/tte/sequential/run-synthetic'
                    invalid=json.loads(json.dumps(BASE));invalid['data_mode']='user_cohort'
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':invalid}).status_code,403)
                    bad_csv='Patient_ID,period,treatment,event,censored,baseline_risk,visit_observed\nREAL-1,0,0,0,0,0,1\n'
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':BASE,'cohort_csv':bad_csv}).status_code,403)
                    future_csv='subject_id,period,treatment,event,censored,baseline_risk,visit_observed,baseline_risk__assessed_period_offset\nSYN-1,0,0,0,0,0,1,inf\n'
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':BASE,'cohort_csv':future_csv}).status_code,422)
                    mcp_auth={'Authorization':'Bearer '+'m'*40,'Accept':'application/json, text/event-stream'}
                    mcp_response=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':'run_sequential_target_trials','arguments':{'protocol':invalid}}})
                    self.assertEqual(mcp_response.status_code,200,mcp_response.text)
                    self.assertIn('SEQUENTIAL_TRIALS_SYNTHETIC_ONLY',mcp_response.text)
                    invalid=json.loads(json.dumps(BASE));invalid['outcome']['surveillance_dependency']='visit_detected_asymptomatic'
                    self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':invalid}).status_code,422)
                    for poisoned in ({**BASE,'title':'SYN-_ABC'},{**BASE,'raw_records':[]}):
                        leak=client.post(endpoint,headers=auth,json={'protocol':poisoned})
                        self.assertEqual(leak.status_code,422,leak.text)
                        self.assertIn('ROW_LEVEL_DATA_PROHIBITED',leak.text)
                    response=client.post(endpoint,headers=auth,json={'protocol':BASE,'cases':400})
                    self.assertEqual(response.status_code,200,response.text)
                    rid=response.json()['run_id']
                    for route in (f'/runs/{rid}',f'/runs/{rid}/report'):
                        report=client.get(route,headers=auth)
                        self.assertEqual(report.status_code,200,report.text)
                        self.assertIn('Sequential target trials',report.text)
                    mcp_summary=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'get_tte_result_summary','arguments':{'run_id':rid}}})
                    self.assertEqual(mcp_summary.status_code,200,mcp_summary.text)
                    self.assertIn('sequential_trials',mcp_summary.text)
                    self.assertIn('comparison_tiers',mcp_summary.text)
                    resources=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':3,'method':'resources/list','params':{}})
                    self.assertIn('emulatrx://schemas/tte-sequential-v1',resources.text)
                    summary=client.get(f'/runs/{rid}/executive-dossier',headers=auth)
                    self.assertEqual(summary.status_code,200,summary.text)
                    self.assertIn('Three-tier comparison',summary.text)
                    from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                    verify_synthetic_run_dir(service.runner._path(rid))
                    manifest=service.runner.artifact_manifest(rid)
                    self.assertTrue(all(len(item['sha256'])==64 for item in manifest['artifacts']))
                    blocked_protocol={**BASE,'min_cluster_ess_per_arm':500.}
                    blocked_response=client.post(endpoint,headers=auth,json={'protocol':blocked_protocol,'cases':400})
                    self.assertEqual(blocked_response.status_code,200,blocked_response.text)
                    blocked_id=blocked_response.json()['run_id']
                    blocked_summary=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':31,'method':'tools/call','params':{'name':'get_tte_result_summary','arguments':{'run_id':blocked_id}}})
                    self.assertIn('sequential_diagnostics',str(service.runner.artifacts(blocked_id)))
                    blocked_payload=json.loads(blocked_summary.json()['result']['content'][0]['text'])
                    self.assertIsNone(blocked_payload['estimates'])
                    self.assertIn('period_diagnostics',blocked_payload['diagnostics'])
                    with patch.dict(os.environ,{'EMULATRX_ENABLE_SEQUENTIAL_TRIALS':'0'}):
                        self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':BASE}).status_code,503)
                        self.assertEqual(client.get(f'/runs/{rid}/artifacts/sequential_estimates.json',headers=auth).status_code,503)
                        self.assertEqual(client.get(f'/runs/{rid}',headers=auth).status_code,503)
                        self.assertEqual(client.get(f'/runs/{rid}/report',headers=auth).status_code,503)
                        disabled_summary=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':4,'method':'tools/call','params':{'name':'get_tte_result_summary','arguments':{'run_id':rid}}})
                        self.assertIn('SEQUENTIAL_TRIALS_DISABLED',disabled_summary.text)
                        disabled_manifest=client.post('/mcp',headers=mcp_auth,json={'jsonrpc':'2.0','id':5,'method':'tools/call','params':{'name':'get_tte_artifact_manifest','arguments':{'run_id':rid}}})
                        self.assertIn('SEQUENTIAL_TRIALS_DISABLED',disabled_manifest.text)

    def test_gate_blocks_effect_files_and_hard_event_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);proto=p/'p.json';proto.write_text(json.dumps(BASE))
            cohort=p/'c.csv';synth_sequential(proto,42,500,cohort)
            with cohort.open() as f: rows=list(csv.DictReader(f))
            headers=list(rows[0])
            for row in rows: row['visit_observed']='1' if row['treatment']=='0' else '0'
            def write():
                with cohort.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)
            write()
            hard=run_sequential(proto,cohort,p/'hard')
            self.assertTrue(hard['surveillance_diagnostics']['warning'])
            self.assertIn('Surveillance intensity asymmetry',(p/'hard'/'sequential_report.html').read_text())
            sparse={**BASE,'min_cluster_ess_per_arm':500.0}
            proto.write_text(json.dumps(sparse))
            with self.assertRaises(GateBlockedError) as cm: run_sequential(proto,cohort,p/'ess')
            self.assertEqual(cm.exception.code,'SEQUENTIAL_SPARSE_EFFECTIVE_SAMPLE')
            proto.write_text(json.dumps(BASE))
            asym=json.loads(json.dumps(BASE));asym['outcome']={'surveillance_dependency':'visit_detected_asymptomatic','max_visit_rate_ratio':1.5}
            proto.write_text(json.dumps(asym))
            with self.assertRaises(GateBlockedError) as cm: run_sequential(proto,cohort,p/'blocked')
            self.assertEqual(cm.exception.code,'SURVEILLANCE_BIAS_UNIDENTIFIABLE_OR_EXCEEDED')
            self.assertEqual(sorted(x.name for x in (p/'blocked').iterdir()),['sequential_diagnostics.json','sequential_report.html'])
            blocked_diag=json.loads((p/'blocked'/'sequential_diagnostics.json').read_text())
            for key in ('ess_by_arm','weighted_smd','max_pre_truncation_weight','surveillance_diagnostics','period_diagnostics'):
                self.assertIn(key,blocked_diag)
            self.assertIn('Analysis blocked',(p/'blocked'/'sequential_report.html').read_text())
            proto.write_text(json.dumps(BASE))
            for row in rows:
                if row['period']=='0': row['treatment']='0'
            write()
            with self.assertRaises(GateBlockedError) as cm: run_sequential(proto,cohort,p/'positivity')
            self.assertEqual(cm.exception.code,'SEQUENTIAL_POSITIVITY_VIOLATION')
            self.assertEqual(sorted(x.name for x in (p/'positivity').iterdir()),['sequential_diagnostics.json','sequential_report.html'])

    def test_subject_block_bootstrap_and_per_protocol_censoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);proto=p/'p.json';proto.write_text(json.dumps(BASE))
            cohort=p/'c.csv';synth_sequential(proto,42,500,cohort)
            data=read_person_period(cohort,BASE)
            itt=_estimate(data,BASE,tiers=False)
            boot=subject_block_bootstrap(data,BASE,replications=20,seed=4)
            self.assertEqual(boot['replications_completed'],20)
            self.assertLess(abs(boot['bootstrap_se_rd']/itt['clustered_sandwich_se_rd']-1),0.5)
            pp={**BASE,'estimand':'per_protocol'}
            per_protocol=_estimate(data,pp,tiers=False)
            self.assertLess(per_protocol['n_person_trial_periods'],itt['n_person_trial_periods'])
            self.assertGreater(per_protocol['clustered_sandwich_se_rd'],0)
            siptw=_estimate(data,{**BASE,'weighting':'siptw'},tiers=False)
            self.assertGreater(siptw['clustered_sandwich_se_rd'],0)

    def test_twelve_origin_truth_recovery_and_three_tiers(self):
        protocol={**BASE,'dgp_treatment_log_odds':-2.0}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);proto=p/'p.json';proto.write_text(json.dumps(protocol))
            cohort=p/'c.csv';synth_sequential(proto,42,1000,cohort)
            result=_estimate(read_person_period(cohort,protocol),protocol)
            truth=sequential_synthetic_truth_rd(protocol)
            self.assertLess(abs(result['risk_difference']-truth),0.03)
            self.assertLess(result['risk_ratio'],1)
            self.assertEqual(len(result['risk_ratio_ci95']),2)
            single=result['comparison_tiers']['tier_1']['single_origin_m0']
            self.assertIn('risk_difference_ci95',single)
            full_width=result['risk_difference_ci95'][1]-result['risk_difference_ci95'][0]
            single_width=single['risk_difference_ci95'][1]-single['risk_difference_ci95'][0]
            self.assertLess(full_width,single_width)
            naive=result['comparison_tiers']['tier_1']['naive_ever_vs_never_primary_event_risk']
            self.assertGreater(abs((naive['1']-naive['0'])-truth),0.1)

    def test_pretruncation_weight_explosion_blocks_before_effect_model(self):
        protocol={**BASE,'weighting':'siptw'}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);proto=p/'p.json';proto.write_text(json.dumps(protocol))
            cohort=p/'c.csv';synth_sequential(proto,42,500,cohort)
            data=read_person_period(cohort,protocol)
            from emulatrx_tte.sequential_trials import _logistic_fit
            def forced_propensity(X,y,w=None):
                return np.array([-7.0,0.,0.]) if X.shape[1]==3 else _logistic_fit(X,y,w)
            with mock.patch('emulatrx_tte.sequential_trials._logistic_fit',side_effect=forced_propensity):
                with self.assertRaises(GateBlockedError) as cm: _estimate(data,protocol,tiers=False)
            self.assertEqual(cm.exception.code,'WEIGHT_EXPLOSION_BLOCKED')

    def test_competing_event_cif_and_invalid_codes(self):
        protocol=json.loads(json.dumps(BASE));protocol['outcome']['competing_event_codes']=[2]
        for bad in (0,1,True,-1):
            invalid=json.loads(json.dumps(BASE));invalid['outcome']['competing_event_codes']=[bad]
            with self.assertRaises(ContractError): validate_sequential_protocol(invalid)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);proto=p/'p.json';proto.write_text(json.dumps(protocol))
            cohort=p/'c.csv';synth_sequential(proto,42,500,cohort)
            with cohort.open() as f: rows=list(csv.DictReader(f))
            converted=0
            for row in rows:
                if row['event']=='1' and converted<20:
                    row['event']='2';converted+=1
            with cohort.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            result=_estimate(read_person_period(cohort,protocol),protocol,tiers=False)
            self.assertEqual(result['total_primary_events']>10,True)
            self.assertTrue(all(0<=v<=1 for values in result['cif_by_arm'].values() for v in values))

    def test_mc_200_clustered_coverage_and_naive_undercoverage(self):
        protocol={**BASE,'dgp_treatment_log_odds':-2.0}
        outcome=evaluate_sequential_coverage_mc(protocol,mc_replications=200,cases=500,seed=42)
        self.assertEqual(outcome['replications_valid'],200)
        self.assertAlmostEqual(outcome['tolerance'][0],0.910,places=3)
        self.assertAlmostEqual(outcome['tolerance'][1],0.990,places=3)
        self.assertTrue(outcome['passes'],outcome)
        self.assertLess(outcome['naive_person_trial_coverage'],0.85)
        self.assertLess(abs(outcome['bootstrap_check']['se_ratio']-1),0.3)

    def test_syn_p01_01_censored_rows_excluded_from_outcome_and_visit_zero_weight_safe(self):
        from scipy.special import expit
        from emulatrx_tte.sequential_trials import _logistic_fit
        protocol={**BASE,'enrollment_periods':3,'trial_followup_periods':4,'positivity_epsilon':1e-4,
                  'max_pre_truncation_stabilized_weight':30.,'weight_truncation_cap':20.,'max_clipped_fraction':.05}
        rng=np.random.default_rng(301);rows=[]
        for i in range(1500):
            x=float(rng.normal());treated=0
            for t in range(6):
                if not treated: treated=int(rng.random()<expit(-1.2+.5*x))
                cens=int(rng.random()<(.40 if treated else .05))
                ev=0 if cens else int(rng.random()<expit(-2.1+.6*x))
                rows.append({'subject_id':f'SYN-{i:06d}','period':t,'treatment':treated,'event':ev,
                             'censored':cens,'visit_observed':1,'baseline_risk':x})
                if ev or cens: break
        seen_outcome_rows=[]
        def spy_fit(X,y,w=None):
            if w is not None:
                seen_outcome_rows.append((len(y),float(np.min(w))))
            return _logistic_fit(X,y,w)
        with mock.patch('emulatrx_tte.sequential_trials._logistic_fit',side_effect=spy_fit):
            res=_estimate(rows,protocol,tiers=False)
        self.assertTrue(seen_outcome_rows)
        # Censored rows are excluded from outcome fitting (fewer rows than total person-trial-periods; all strictly positive weights).
        self.assertLess(seen_outcome_rows[0][0],res['n_person_trial_periods'])
        self.assertGreater(seen_outcome_rows[0][1],0.0)
        # Null DGP with 40% vs 5% differential censoring must remain unbiased (old bug produced RD < -0.10).
        self.assertLess(abs(res['risk_difference']),0.02,res)
        self.assertLessEqual(res['risk_difference_ci95'][0],0.0)
        self.assertGreaterEqual(res['risk_difference_ci95'][1],0.0)
        # Zero-weight period cell in _visit_diagnostics must not raise ZeroDivisionError.
        visit_protocol={**BASE,'trial_followup_periods':2}
        visit_rows=[{'visit':1},{'visit':1},{'visit':1},{'visit':0}]
        diag,overall=_visit_diagnostics(visit_rows,np.array([0,1,0,1]),np.array([0,1]),np.array([0,0,1,1]),np.array([1.,1.,1.,0.]),visit_protocol)
        self.assertEqual(diag['zero_or_missing_visit_periods'],[1])
        self.assertEqual(overall,1.0)

    def test_syn_p01_02_high_differential_censoring_null_dgp_itt_pp_and_competing(self):
        from scipy.special import expit
        base_proto={**BASE,'enrollment_periods':4,'trial_followup_periods':5,
                    'covariates':{'tv_risk':{'assessed_period_offset':0}},'positivity_epsilon':1e-4,
                    'max_pre_truncation_stabilized_weight':30.,'weight_truncation_cap':20.,'max_clipped_fraction':.05}
        # High differential censoring null DGP (ITT, Per-Protocol, and Competing Risk):
        # All three regimes trigger severe bias (|RD| > 0.04) under pre-fix lagged/y=0 censoring
        # while the fixed estimator stays within |RD| < 0.02 with 95% CI covering 0.
        for label,estimand,competing,seed,c_int,c_a,c_al,h_int,h_l in (
            ('itt_time_varying_diff_censoring','itt',[],401,-2.3,2.0,0.6,-1.9,1.2),
            ('per_protocol_time_varying_diff_censoring','per_protocol',[],402,-2.7,1.4,0.7,-2.5,1.3),
            ('per_protocol_competing_diff_censoring','per_protocol',[2],404,-2.7,1.4,0.7,-2.5,1.3),
        ):
            with self.subTest(case=label):
                proto={**base_proto,'estimand':estimand,
                       'outcome':{'surveillance_dependency':'hard_clinical_event','competing_event_codes':competing}}
                rng=np.random.default_rng(seed);rows=[]
                for i in range(3500):
                    prev=0.0;treated=0;a0=None
                    for t in range(8):
                        sev=0.5*prev+float(rng.uniform(-0.8,0.8));prev=sev
                        if not treated: treated=int(rng.random()<expit(-1.3+0.5*sev))
                        if a0 is None: a0=treated
                        a_cens=treated if estimand=='per_protocol' else a0
                        p_cens=expit(c_int+c_a*a_cens+0.6*sev+c_al*a_cens*sev)
                        cens=int(rng.random()<p_cens)
                        if cens:
                            ev=0
                        else:
                            u_draw=rng.random()
                            h1=expit(h_int+h_l*sev)
                            h2=expit(-3.5+0.7*sev) if competing else 0.0
                            ev=1 if u_draw<h1 else (2 if (competing and u_draw<h1+h2) else 0)
                        rows.append({'subject_id':f'SYN-{i:06d}','period':t,'treatment':treated,'event':ev,
                                     'censored':cens,'visit_observed':1,'tv_risk':sev})
                        if ev or cens: break
                res=_estimate(rows,proto,tiers=False)
                self.assertLess(abs(res['risk_difference']),0.02,f'{label}: RD={res["risk_difference"]}')
                self.assertGreater(res['clustered_sandwich_se_rd'],0.0)
                self.assertLessEqual(res['risk_difference_ci95'][0],0.0)
                self.assertGreaterEqual(res['risk_difference_ci95'][1],0.0)
                self.assertTrue(all(0.0<=v<=1.0 for vals in res['cif_by_arm'].values() for v in vals))

    def test_syn_p01_03_ipcw_same_period_alignment_and_small_cluster_gate(self):
        from scipy.special import expit
        from emulatrx_tte.sequential_trials import _logistic_fit, stack_trials
        # 1. Deterministic same-period IPCW alignment check on K=2 trial:
        # Verify u=1 outcome weights equal w[j] * (cn[0]/cp[0]) * (cn[1]/cp[1]) (inclusive of u=1),
        # NOT the lagged u=0 weight w[j] * (cn[0]/cp[0]).
        k2_proto={**BASE,'enrollment_periods':2,'trial_followup_periods':2,'estimand':'itt',
                  'covariates':{'tv_risk':{'assessed_period_offset':0}},'positivity_epsilon':1e-4,
                  'max_pre_truncation_stabilized_weight':30.,'weight_truncation_cap':20.,'max_clipped_fraction':.05}
        rng=np.random.default_rng(502);k2_rows=[]
        for i in range(4000):
            x0=float(rng.uniform(-0.8,0.8));treated=int(rng.random()<expit(-0.2+0.4*x0))
            for t in range(3):
                sev=x0 if t==0 else x0+float(rng.uniform(-1.0,1.0))
                if t>0 and not treated: treated=int(rng.random()<expit(-1.5+0.4*sev))
                p_cens=expit(-3.0) if t==0 else expit(-1.8+1.4*treated+1.5*(sev-x0))
                cens=int(rng.random()<p_cens)
                ev=0 if cens else int(rng.random()<expit(-2.0+1.5*sev))
                k2_rows.append({'subject_id':f'SYN-{i:06d}','period':t,'treatment':treated,'event':ev,
                                'censored':cens,'visit_observed':1,'tv_risk':sev})
                if ev or cens: break
        fit_calls=[]
        def spy_fit(X,y,w=None):
            coef=_logistic_fit(X,y,w)
            fit_calls.append((X.copy(),y.copy(),None if w is None else np.asarray(w,float).copy(),coef.copy()))
            return coef
        with mock.patch('emulatrx_tte.sequential_trials._logistic_fit',side_effect=spy_fit):
            k2_res=_estimate(k2_rows,k2_proto,inference=False,tiers=False)
        self.assertLess(abs(k2_res['risk_difference']),0.02,k2_res)
        # fit_calls order: [0]=propensity (X0), [1]=censor denom (CT), [2]=censor num (CNum), [3]=outcome (Z[obs], W[obs])
        X0,A_fit,_,alpha=fit_calls[0]
        CT,_,_,delta=fit_calls[1]
        CNum,_,_,eta=fit_calls[2]
        _,_,W_obs,_=fit_calls[3]
        starts,follow=stack_trials(k2_rows,k2_proto)
        e=expit(X0@alpha);w0=np.where(A_fit==1,1-e,e)
        cp=expit(CT@delta);cn=expit(CNum@eta)
        retained=np.array([1-r['censored'] for r in follow])
        expected_w=w0[[r['start'] for r in follow]].copy()
        lagged_w=w0[[r['start'] for r in follow]].copy()
        run_inc=np.ones(len(starts));run_lag=np.ones(len(starts))
        for h,r in enumerate(follow):
            j=r['start']
            lagged_w[h]*=run_lag[j]
            if retained[h]:
                run_lag[j]*=cn[h]/cp[h]
                run_inc[j]*=cn[h]/cp[h]
                expected_w[h]*=run_inc[j]
            else:
                expected_w[h]=0.0
        obs=retained==1
        u_obs=np.array([r['u'] for r in follow])[obs]
        self.assertTrue(np.allclose(W_obs,expected_w[obs],rtol=1e-10,atol=1e-10))
        self.assertGreater(float(np.max(np.abs(W_obs[u_obs==1]-lagged_w[obs][u_obs==1]))),0.05)

        # 2. Verify small-cluster (<30 ESS per arm) triggers GateBlockedError cleanly without unhandled exception.
        proto={**BASE,'enrollment_periods':2,'trial_followup_periods':3,'min_cluster_ess_per_arm':30.}
        rng=np.random.default_rng(501);tiny_rows=[]
        for i in range(40):
            x=float(rng.uniform(-0.5,0.5))
            for t in range(4):
                tr=int(i<10 or (10<=i<20 and t>=1))
                ev=int(t==2 and (i<6 or 20<=i<26))
                cens=int(ev==0 and t==1 and i>=35)
                tiny_rows.append({'subject_id':f'SYN-{i:06d}','period':t,'treatment':tr,'event':ev,
                                  'censored':cens,'visit_observed':1,'baseline_risk':x})
                if ev or cens: break
        with self.assertRaises(GateBlockedError) as cm:
            _estimate(tiny_rows,proto,tiers=False)
        self.assertEqual(cm.exception.code,'SEQUENTIAL_SPARSE_EFFECTIVE_SAMPLE')

if __name__=='__main__': unittest.main()
