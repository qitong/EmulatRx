"""W3 synthetic longitudinal wizard boundaries and presentation contract."""
import copy
import base64
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from emulatrx_tte._common import ContractError
from emulatrx_preview.dualmode_views import workbench_home_view
from emulatrx_preview.wizard_longitudinal import execute_wizard_longitudinal

ROOT = Path(__file__).resolve().parents[1]
SEQUENTIAL = json.loads((ROOT / 'examples/tte_sequential_v1.json').read_text())
GFORMULA = json.loads((ROOT / 'examples/tte_gformula_v1.json').read_text())


class WizardLongitudinalTest(unittest.TestCase):
    def test_http_boundaries_and_zero_run_files(self):
        from starlette.testclient import TestClient
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'web').write_text('w' * 40)
            (root / 'mcp').write_text('m' * 40)
            env = {'EMULATRX_RUNS_DIR':str(root / 'runs'), 'EMULATRX_WEB_PASSWORD_FILE':str(root / 'web'), 'EMULATRX_MCP_TOKEN_FILE':str(root / 'mcp'), 'EMULATRX_ALLOWED_HOSTS':'testserver', 'EMULATRX_CODE_COMMIT':'c' * 40, 'EMULATRX_CODE_DIRTY':'false'}
            auth = {'Authorization':'Basic ' + base64.b64encode(('preview:' + 'w' * 40).encode()).decode()}
            bearer = {'Authorization':'Bearer ' + 'm' * 40}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                with TestClient(service.app) as client:
                    url = '/api/v1/tte/wizard-longitudinal/sequential/run-synthetic'
                    forbidden = (
                        {'session_id':'bound-upload', 'protocol':SEQUENTIAL},
                        {'session_id':None, 'protocol':SEQUENTIAL},
                        {'cohort_csv':'subject_id,period\nREAL-1,0\n', 'protocol':SEQUENTIAL},
                        {'project_mode':'user_cohort', 'protocol':SEQUENTIAL},
                        {'protocol':{**SEQUENTIAL, 'session_id':'bound-upload'}},
                    )
                    for payload in forbidden:
                        response = client.post(url, headers=auth, json=payload)
                        self.assertEqual(response.status_code, 403, payload)
                        self.assertEqual(response.json()['code'], 'WIZARD_LONGITUDINAL_SYNTHETIC_ONLY')
                    self.assertEqual(client.post(url, headers=bearer, json=forbidden[0]).status_code, 403)
                    self.assertEqual(client.post(url, json={'protocol':SEQUENTIAL}).status_code, 401)
                    p = copy.deepcopy(SEQUENTIAL)
                    p['outcome']['surveillance_dependency'] = 'visit_detected_asymptomatic'
                    self.assertEqual(client.post(url, headers=auth, json={'protocol':p}).status_code, 422)
                    with mock.patch.dict(os.environ, {'EMULATRX_ENABLE_WIZARD_LONGITUDINAL':'0'}):
                        response = client.post(url, headers=auth, json={'protocol':SEQUENTIAL})
                        self.assertEqual(response.status_code, 503)
                    self.assertEqual(list((root / 'runs').rglob('run_manifest.json')), [])
                    self.assertEqual(list((root / 'runs').rglob('status.json')), [])

    def test_syn_w3_01_page_and_schema_enums(self):
        page = workbench_home_view()
        self.assertIn('id="l2-visit-ratio" type="number" min="1" max="3" step="any" value=""', page)
        self.assertIn('id="l3-calibration" type="number" min="0" max="0.15" step="any" value=""', page)
        for label in ('hard_clinical_event', 'visit_detected_asymptomatic', 'threshold_dynamic', 'AbortController'):
            self.assertIn(label, page)
        self.assertNotIn('{longitudinal_switch_html}', page)
        w3_only = workbench_home_view(wizard_ccw_enabled=False)
        self.assertIn('id="sim-step3-design-switcher"', w3_only)
        self.assertIn('id="btn-sim-design-sequential"', w3_only)
        self.assertNotIn('id="btn-sim-design-ccw"', w3_only)
        w3_disabled = workbench_home_view(wizard_longitudinal_enabled=False)
        self.assertNotIn('id="btn-sim-design-sequential"', w3_disabled)
        benchmark_disabled = workbench_home_view(benchmarking_enabled=False)
        self.assertNotIn('step5-benchmark-drawer', benchmark_disabled)

    @unittest.skipUnless(shutil.which('node'), 'Node.js is needed for the inline browser script check')
    def test_syn_w3_01_ui_scenario_and_independent_switch(self):
        script = r'''
const fs = require('fs'), vm = require('vm');
const values = {
  'l2-scenario':'zero_support', 'l2-surveillance':'hard_clinical_event', 'l2-seed':'42',
  'l2-cases':'500', 'l2-enrollment':'12', 'l2-followup':'4', 'l2-estimand':'ITT', 'l2-weighting':'overlap',
  'l3-threshold':'', 'l3-calibration':'', 'l3-seed':'42', 'l3-cases':'500', 'l3-followup':'3',
  'l3-kind':'continuous', 'l3-lag':'1', 'l3-operator':'>=', 'l3-mc':'2000', 'l3-bootstrap':'40'
};
const visible = {}, active = {};
const context = {
  STATE:{mode:'simulated_cohort',simDesignMode:'sequential',currentStep:3,longitudinalResult:{gate_passed:true}},
  BOOT:{wizard_ccw_enabled:false,wizard_longitudinal_enabled:true},
  document:{getElementById:id => ({value:values[id] ?? '',checked:false,classList:{toggle:(name,state) => {if(name==='hidden') visible[id]=!state; if(name==='active') active[id]=state;}}})},
  goStep:n => {context.STATE.currentStep=n;}, invalidateDownstream:() => {},
  syncCcwPanelsVisibility:() => {}, switchSimDesignMode:() => {}, showError:() => {},
  isCcwActive:() => false,
  setStep4Locked:() => {}, setStep5Enabled:() => {}, preflightFreshPassed:() => false,
  renderStudyTimeline:() => {}, renderSummaryChips:() => {}
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
const l2 = vm.runInContext("longitudinalRequest('sequential')", context);
if (l2.scenario !== 'zero_support' || l2.protocol.data_mode !== 'synthetic_only') throw Error('L2 scenario not serialized');
vm.runInContext('invalidateDownstream(4)', context);
if (context.STATE.longitudinalResult !== null) throw Error('stale result retained after edit');
vm.runInContext('syncCcwPanelsVisibility()', context);
if (!visible['sim-step3-design-switcher'] || visible['btn-sim-design-ccw']) throw Error('independent W3 switch hidden');
if (active['btn-sim-design-static'] || !active['btn-sim-design-sequential']) throw Error('incorrect design selection');
vm.runInContext("switchSimDesignMode('static')", context);
if (context.STATE.simDesignMode !== 'static') throw Error('cannot leave W3 when CCW is disabled');
context.STATE.simDesignMode='gformula';
try { vm.runInContext("longitudinalRequest('gformula')", context); throw Error('missing threshold accepted'); }
catch (err) { if (err.message === 'missing threshold accepted') throw err; }
values['l3-threshold']='0.5'; values['l3-calibration']='0.1';
const l3 = vm.runInContext("longitudinalRequest('gformula')", context);
if (l3.protocol.calibration_gate.max_abs_natural_course_cif_residual !== 0.1) throw Error('L3 threshold not serialized');
'''
        result = subprocess.run(
            ['node', '-e', script, str(ROOT / 'emulatrx_preview/wizard_longitudinal_ui.js')],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_syn_w3_02_missing_thresholds_are_rejected_before_run(self):
        class UnusedRunner:
            def run_sequential_synthetic(self, *args, **kwargs):
                raise AssertionError('invalid protocol reached runner')
            run_gformula_synthetic = run_sequential_synthetic
        from emulatrx_tte.sequential_trials import validate_sequential_protocol
        from emulatrx_tte.gformula import validate_gformula_protocol
        p = copy.deepcopy(SEQUENTIAL)
        p['outcome']['surveillance_dependency'] = 'visit_detected_asymptomatic'
        with self.assertRaises(ContractError) as exc:
            validate_sequential_protocol(p)
        self.assertEqual(exc.exception.code, 'MISSING_PRESPECIFIED_SURVEILLANCE_GATE')
        p = copy.deepcopy(GFORMULA)
        p['calibration_gate'].pop('max_abs_natural_course_cif_residual')
        with self.assertRaises(ContractError) as exc:
            validate_gformula_protocol(p)
        self.assertEqual(exc.exception.code, 'MISSING_PRESPECIFIED_CALIBRATION_THRESHOLD')
        for key in ('session_id', 'cohort_csv', 'source_mode'):
            payload = {'protocol': SEQUENTIAL, key: 'user_cohort' if key == 'source_mode' else 'x'}
            with self.assertRaises(ContractError) as exc:
                execute_wizard_longitudinal(payload, UnusedRunner(), 'sequential')
            self.assertEqual(exc.exception.code, 'WIZARD_LONGITUDINAL_SYNTHETIC_ONLY')

    def test_syn_w3_03_switches(self):
        with mock.patch.dict(os.environ, {'EMULATRX_ENABLE_WIZARD_LONGITUDINAL':'0'}):
            with self.assertRaises(ContractError) as exc:
                execute_wizard_longitudinal({'protocol':SEQUENTIAL}, object(), 'sequential')
            self.assertEqual(exc.exception.code, 'WIZARD_LONGITUDINAL_DISABLED')
        with mock.patch.dict(os.environ, {'EMULATRX_ENABLE_SEQUENTIAL_TRIALS':'0'}):
            with self.assertRaises(ContractError) as exc:
                execute_wizard_longitudinal({'protocol':SEQUENTIAL}, object(), 'sequential')
            self.assertEqual(exc.exception.code, 'SEQUENTIAL_TRIALS_DISABLED')
        with mock.patch.dict(os.environ, {'EMULATRX_ENABLE_GFORMULA':'0'}):
            with self.assertRaises(ContractError) as exc:
                execute_wizard_longitudinal({'protocol':GFORMULA}, object(), 'gformula')
            self.assertEqual(exc.exception.code, 'GFORMULA_DISABLED')

    def test_syn_w3_01_l2_passed_and_blocked_scenarios(self):
        from emulatrx_preview.tte_runner import TTERunner
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp) / 'runs')
            passed = execute_wizard_longitudinal({'protocol':SEQUENTIAL, 'cases':500, 'scenario':'standard'}, runner, 'sequential')
            self.assertEqual((passed['gate_status'], passed['exit_code']), ('passed', 0))
            self.assertTrue(passed['estimates'])
            self.assertIn('<svg', passed['curve_svg'])
            self.assertTrue(passed['benchmark_badges_enabled'])
            self.assertNotIn('cohort.csv', {p.name for p in runner._path(passed['run_id']).iterdir()})

            asym_protocol = copy.deepcopy(SEQUENTIAL)
            asym_protocol['outcome'].update(surveillance_dependency='visit_detected_asymptomatic', max_visit_rate_ratio=1.5)
            for scenario, protocol, expected_code in (
                ('visit_asymmetry', asym_protocol, 'SURVEILLANCE_BIAS_UNIDENTIFIABLE_OR_EXCEEDED'),
                ('zero_support', SEQUENTIAL, 'SEQUENTIAL_POSITIVITY_VIOLATION'),
            ):
                blocked = execute_wizard_longitudinal({'protocol':protocol, 'cases':500, 'scenario':scenario}, runner, 'sequential')
                self.assertEqual((blocked['gate_status'], blocked['exit_code'], blocked['error_code']), ('blocked', 3, expected_code))
                self.assertIsNone(blocked['estimates'])
                self.assertIsNone(blocked['curve_svg'])
                self.assertEqual(blocked['benchmark_badges'], ['disabled'] * 3)
                files = {p.name for p in runner._path(blocked['run_id']).iterdir()}
                self.assertNotIn('sequential_estimates.json', files)
                self.assertNotIn('sequential_cif_comparison.svg', files)

    def test_syn_w3_02_l3_passed_and_calibration_blocked(self):
        from emulatrx_preview.tte_runner import TTERunner
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp) / 'runs')
            protocol = copy.deepcopy(GFORMULA)
            protocol.update(mc_size=2000, bootstrap_iterations=40)
            passed = execute_wizard_longitudinal({'protocol':protocol, 'cases':500}, runner, 'gformula')
            self.assertEqual((passed['gate_status'], passed['exit_code']), ('passed', 0))
            self.assertTrue(passed['estimates'])
            self.assertIn('<svg', passed['curve_svg'])
            self.assertNotIn('cohort.csv', {p.name for p in runner._path(passed['run_id']).iterdir()})

            protocol['calibration_gate']['max_abs_natural_course_cif_residual'] = 1e-6
            blocked = execute_wizard_longitudinal({'protocol':protocol, 'cases':500}, runner, 'gformula')
            self.assertEqual((blocked['gate_status'], blocked['exit_code'], blocked['error_code']), ('blocked', 3, 'NATURAL_COURSE_MISCALIBRATION_BLOCKED'))
            self.assertIsNone(blocked['estimates'])
            self.assertIsNone(blocked['curve_svg'])
            files = {p.name for p in runner._path(blocked['run_id']).iterdir()}
            self.assertNotIn('gformula_estimates.json', files)
            self.assertNotIn('gformula_cif_curves.svg', files)


if __name__ == '__main__':
    unittest.main()
