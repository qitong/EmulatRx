"""End-to-end synthetic-only EmulatRx-E1 wizard CCW contract tests."""
from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from starlette.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = '/api/v1/tte/ccw/run-synthetic'
WIZARD_JS = ROOT / 'emulatrx_preview' / 'wizard_ccw_ui.js'


class WizardCcwTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / 'web_secret').write_text('w' * 40, encoding='utf-8')
        (root / 'mcp_secret').write_text('m' * 40, encoding='utf-8')
        self.env = mock.patch.dict(os.environ, {
            'EMULATRX_RUNS_DIR': str(root / 'data'),
            'EMULATRX_WEB_PASSWORD_FILE': str(root / 'web_secret'),
            'EMULATRX_MCP_TOKEN_FILE': str(root / 'mcp_secret'),
            'EMULATRX_CODE_COMMIT': 'c' * 40,
            'EMULATRX_CODE_DIRTY': 'false',
            'EMULATRX_ALLOWED_HOSTS': 'testserver',
            'EMULATRX_TTE_DEPENDENCY_COMMIT': 'c' * 40,
            'EMULATRX_ENABLE_WIZARD_CCW': '1',
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        from emulatrx_preview import app as preview_app
        self.service = importlib.reload(preview_app)
        self.client = TestClient(self.service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.auth = {'Authorization': 'Basic ' + base64.b64encode(('preview:' + 'w' * 40).encode()).decode()}

    def post(self, data):
        return self.client.post(ENDPOINT, headers=self.auth, json=data)

    def test_curve_legends_distinguish_naive_groups_from_ccw_strategies(self):
        source = WIZARD_JS.read_text(encoding='utf-8')
        page = self.client.get('/', headers=self.auth).text
        naive_call = "'朴素事后分组：不朽时间偏倚 CIF', '事后未启动组', '事后曾启动组'"
        ccw_call = "'双侧 CCW 校正：分臂 CIF', '策略 0：始终未启动', '策略 1：宽限期内启动'"
        for rendered in (source, page):
            self.assertIn(naive_call, rendered)
            self.assertIn(ccw_call, rendered)
            self.assertIn('${escHtml(label0)}', rendered)
            self.assertIn('${escHtml(label1)}', rendered)

        node = shutil.which('node')
        if not node:
            self.skipTest('Node.js unavailable for runtime SVG legend assertion')
        smoke = r'''
const fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const context = {escHtml: s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;')};
vm.createContext(context);
vm.runInContext(source, context);
const rows = [{time_day:0,a:0,b:0},{time_day:10,a:0.1,b:0.2}];
const naive = context.ccwCurveSvg(rows, 'a', 'b', '朴素图', '事后未启动组', '事后曾启动组');
const corrected = context.ccwCurveSvg(rows, 'a', 'b', 'CCW 图', '策略 0：始终未启动', '策略 1：宽限期内启动');
process.stdout.write(JSON.stringify({naive, corrected}));
'''
        run = subprocess.run([node, '-e', smoke, str(WIZARD_JS)], capture_output=True, text=True, check=True)
        legends = json.loads(run.stdout)
        self.assertIn('事后未启动组', legends['naive'])
        self.assertIn('事后曾启动组', legends['naive'])
        self.assertNotIn('策略 0：始终未启动', legends['naive'])
        self.assertIn('策略 0：始终未启动', legends['corrected'])
        self.assertIn('策略 1：宽限期内启动', legends['corrected'])
        self.assertNotIn('事后曾启动组', legends['corrected'])

    def test_positive_1_null_effect_immortal_time_debiasing(self):
        home = self.client.get('/', headers=self.auth)
        self.assertEqual(home.status_code, 200)
        self.assertIn('btn-enter-wizard-ccw', home.text)
        self.assertIn('runWizardSyntheticCcw', home.text)
        self.assertIn('renderCcwStep5', home.text)
        self.assertIn('synthetic_only', home.text)
        resp = self.post({'source_mode': 'synthetic_only', 'seed': 20261130,
                          'scenario': 'null_effect', 'grace_period_days': 60})
        self.assertEqual(resp.status_code, 200, resp.text[:700])
        d = resp.json()
        self.assertEqual(d['gate_status'], 'passed')
        self.assertEqual(d['source_mode'], 'synthetic_only')
        self.assertEqual(d['case_count'], 1800)
        self.assertEqual(d['attrition']['total_clones_created'], 3600)
        tiers = d['clinical_comparison_ladder']
        self.assertLess(tiers['tier_1_unadjusted_crude']['crude_rd_cif'], -0.10)
        self.assertLess(tiers['tier_2_conventional_ps']['psm_1to1']['psm_rd_cif'], -0.10)
        lo, hi = tiers['tier_3_target_trial_emulation']['tte_rd_ci_95']
        self.assertLessEqual(lo, 0)
        self.assertGreaterEqual(hi, 0)
        self.assertTrue(d['curves']['naive_cif'])
        self.assertTrue(d['curves']['ccw_cif'])
        detail = self.client.get(d['run_url'], headers=self.auth)
        self.assertEqual(detail.status_code, 200)
        self.assertIn('synthetic_only', detail.text)

    def test_positive_2_protective_effect_and_xss_escaping(self):
        title = '<img src=x onerror=alert(123)>'
        resp = self.post({'scenario': 'protective_effect', 'study_title': title,
                          'source_mode': 'synthetic_only', 'seed': 20261130})
        self.assertEqual(resp.status_code, 200, resp.text[:700])
        d = resp.json()
        self.assertTrue(d['gate_passed'], d.get('gate_failures'))
        horizon = d['ccw_estimates']['horizon_estimates'][-1]
        truth = d['dgp_truth']['horizons']['180']['true_rd_event1']
        self.assertLessEqual(horizon['ccw_rd_event1_ci_lower'], truth)
        self.assertGreaterEqual(horizon['ccw_rd_event1_ci_upper'], truth)
        self.assertLess(horizon['ccw_rd_event1_ci_upper'], 0)
        report = self.client.get(d['report_url'], headers=self.auth)
        self.assertEqual(report.status_code, 200)
        self.assertIn('synthetic_only', report.text)
        self.assertIn('非真实患者数据', report.text)
        self.assertNotIn(title, report.text)
        self.assertIn('&lt;img', report.text)

    def test_negative_1_invalid_grace_period_and_grid_blocked(self):
        for data in ({'grace_period_days': 0}, {'grace_period_days': 180},
                     {'grace_period_days': -1}, {'grace_period_days': 65},
                     {'period_length_days': 0}, {'max_followup_days': 65}):
            with self.subTest(data=data):
                resp = self.post(data)
                self.assertIn(resp.status_code, (400, 422))
                self.assertEqual(resp.json()['code'], 'INVALID_TIMELINE_WINDOW')
                self.assertNotIn('ccw_estimates', resp.json())

    def test_negative_2_real_data_and_non_syn_boundary_blocked(self):
        for data in ({'source_mode': 'user_cohort'}, {'source_mode': None},
                     {'project_mode': 'user_cohort'}, {'session_id': 'abc'},
                     {'session_id': ''}, {'patient_id': 'PT-0001'},
                     {'subject_id': 'PT-0001'},
                     {'subject_ids': ['SYN-0001', 'PT-0002']},
                     {'cohort_rows': [{'subject_id': 'PT-0001'}]}):
            with self.subTest(data=data):
                resp = self.post(data)
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(resp.json()['code'], 'SYNTHETIC_ONLY_VIOLATION')
        # The user-cohort mode exposes no active synthetic entry. Its switcher is sim-only.
        home = self.client.get('/', headers=self.auth).text
        self.assertIn("if (STATE.mode !== 'simulated_cohort' || !BOOT.wizard_ccw_enabled) return", home)

    def test_negative_3_extreme_weight_gate_fail_closed(self):
        resp = self.post({'source_mode': 'synthetic_only', 'diagnostic_gates': {
            'max_pre_truncation_weight': 1.01}})
        self.assertEqual(resp.status_code, 200, resp.text[:700])
        d = resp.json()
        self.assertEqual(d['exit_code'], 3)
        self.assertEqual(d['gate_status'], 'blocked')
        self.assertIn('PRE_TRUNCATION_WEIGHT_EXCEEDED', [x['code'] for x in d['gate_failures']])
        for key in ('ccw_estimates', 'clinical_comparison_ladder', 'what_tte_controlled_beyond_psm', 'curves'):
            self.assertIsNone(d[key])
        self.assertTrue(d['diagnostics'])
        self.assertTrue(d['attrition'])
        report = self.client.get(d['report_url'], headers=self.auth)
        self.assertEqual(report.status_code, 200)
        self.assertIn('诊断门禁未通过', report.text)
        self.assertNotIn('ccw_rd_event1', report.text)
        self.assertNotIn('ccw_estimates.json', d['available_artifacts'])

    def test_negative_4_rollback_switch_and_frozen_files(self):
        with mock.patch.dict(os.environ, {'EMULATRX_ENABLE_WIZARD_CCW': '0'}):
            home = self.client.get('/', headers=self.auth)
            self.assertEqual(home.status_code, 200)
            self.assertNotIn('btn-enter-wizard-ccw', home.text)
            boot = self.client.get('/api/workbench/bootstrap', headers=self.auth)
            self.assertFalse(boot.json()['wizard_ccw_enabled'])
            resp = self.post({})
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()['code'], 'WIZARD_CCW_FEATURE_DISABLED')
        # Use baseline content hashes: Actions/checkout is shallow and does not retain the base commit.
        frozen_sha256 = {
            'v1-codebase.ipynb': 'eecb5a577512e21dd099f4710815008abb9c705f343746cd4eab199fcedce773',
            'environment.yml': '22f7c435f9858d907d292826c24eeb5b04aa6500d9afe149a4d26d667d307b2e',
            'emulatrx_tte/ccw.py': '627c60649dfc7b7879ecf732590313a565fb12b0fe6dc03e98dbc7c8f9072b1e',
        }
        for frozen, baseline_digest in frozen_sha256.items():
            self.assertEqual(hashlib.sha256((ROOT / frozen).read_bytes()).hexdigest(), baseline_digest)


if __name__ == '__main__':
    unittest.main()
