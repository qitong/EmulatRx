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
import os
import subprocess
import sys
import numpy as np

from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError, GateBlockedError
from emulatrx_tte.sequential_trials import _estimate, _safe_public, evaluate_sequential_coverage_mc, read_person_period, run_sequential, sequential_synthetic_truth_rd, subject_block_bootstrap, synth_sequential, validate_sequential_protocol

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
                    response=client.post(endpoint,headers=auth,json={'protocol':BASE,'cases':400})
                    self.assertEqual(response.status_code,200,response.text)
                    rid=response.json()['run_id']
                    summary=client.get(f'/runs/{rid}/executive-dossier',headers=auth)
                    self.assertEqual(summary.status_code,200,summary.text)
                    self.assertIn('Three-tier comparison',summary.text)
                    from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                    verify_synthetic_run_dir(service.runner._path(rid))
                    manifest=service.runner.artifact_manifest(rid)
                    self.assertTrue(all(len(item['sha256'])==64 for item in manifest['artifacts']))
                    with patch.dict(os.environ,{'EMULATRX_ENABLE_SEQUENTIAL_TRIALS':'0'}):
                        self.assertEqual(client.post(endpoint,headers=auth,json={'protocol':BASE}).status_code,503)
                        self.assertEqual(client.get(f'/runs/{rid}/artifacts/sequential_estimates.json',headers=auth).status_code,503)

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

if __name__=='__main__': unittest.main()
