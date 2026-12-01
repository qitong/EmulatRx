"""Synthetic-only EmulatRx-E2 single-subject dual-clone timeline contract tests."""
from __future__ import annotations

import base64
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_tte.ccw import clone_and_censor


ROOT = Path(__file__).resolve().parents[1]
RUN_ENDPOINT = "/api/v1/tte/ccw/run-synthetic"
WIZARD_JS = ROOT / "emulatrx_preview" / "wizard_ccw_ui.js"
NOTICE = (
    "synthetic_only 纯合成教学演示：单主体克隆时间轴仅用于解释 CCW 的对称克隆与人工删失计算机制，"
    "绝不输出个体反事实效果（ITE）、个体生存预测或临床治疗建议"
)
FATES = (
    "early_event_within_grace",
    "initiated_within_grace",
    "uninitiated_censored_arm1",
    "admin_censored",
)
CLONE_FIELDS = (
    "T_clone",
    "event_clone",
    "artificial_censored",
    "censor_period",
    "last_uncensored_period",
)
EFFECT_KEYS = (
    "ccw_estimates",
    "clinical_comparison_ladder",
    "what_tte_controlled_beyond_psm",
    "curves",
    "ite",
    "individual_treatment_effect",
    "individual_benefit_difference",
)


def _canon(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item") and not isinstance(value, (bytes, str)):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    return json.loads(json.dumps(value))


class WizardCcwSingleSubjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "web_secret").write_text("w" * 40, encoding="utf-8")
        (root / "mcp_secret").write_text("m" * 40, encoding="utf-8")
        (root / "user_tokens.json").write_text(
            json.dumps({"zhangsan": "z" * 40, "lisi": "l" * 40}),
            encoding="utf-8",
        )
        self.env = mock.patch.dict(os.environ, {
            "EMULATRX_RUNS_DIR": str(root / "data"),
            "EMULATRX_WEB_PASSWORD_FILE": str(root / "web_secret"),
            "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp_secret"),
            "EMULATRX_MCP_USER_TOKENS_FILE": str(root / "user_tokens.json"),
            "EMULATRX_CODE_COMMIT": "c" * 40,
            "EMULATRX_CODE_DIRTY": "false",
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_TTE_DEPENDENCY_COMMIT": "c" * 40,
            "EMULATRX_ENABLE_WIZARD_CCW": "1",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        from emulatrx_preview import app as preview_app
        self.service = importlib.reload(preview_app)
        self.client = TestClient(self.service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
        self.zhang = {"Authorization": "Bearer " + "z" * 40}
        self.lisi = {"Authorization": "Bearer " + "l" * 40}

    def _run(self, data, headers=None):
        payload = {
            "source_mode": "synthetic_only",
            "seed": 20261130,
            "cases": 300,
            "bootstrap_iterations": 10,
            "scenario": "null_effect",
        }
        payload.update(data)
        return self.client.post(RUN_ENDPOINT, headers=headers or self.auth, json=payload)

    def test_frontend_timeline_contract_and_xss_escape(self):
        source = WIZARD_JS.read_text(encoding="utf-8")
        page = self.client.get("/", headers=self.auth).text
        self.assertIn(NOTICE, source)
        self.assertIn(NOTICE, page)
        self.assertIn("returnCcwCohortDiagnostics", source)
        self.assertIn("返回总体诊断与对比曲线", source)
        self.assertIn('data-lane="${key}"', source)
        self.assertIn("lane('observed'", source)
        self.assertIn("lane('strategy-1'", source)
        self.assertIn("lane('strategy-0'", source)
        self.assertIn("if (!isCcwActive() || !STATE.ccwResult || !STATE.ccwResult.run_id) return;", source)
        self.assertIn("step4-ccw-panel", page)
        self.assertIn('class="hidden" data-wizard-ccw-step="4"', page)

        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js unavailable for runtime SVG assertion")
        smoke = r"""
const fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const context = {escHtml: s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;')};
vm.createContext(context);
vm.runInContext(source, context);
const malicious = '<img src=x onerror=alert(1)>';
const card = context.renderCcwSubjectTimelineCard({
  synthetic_only: true,
  gate_status: 'passed',
  grace_period_days: 60,
  max_followup_days: 180,
  subject: {
    subject_id: 'SYN-000001',
    fate: 'initiated_within_grace',
    label_zh: malicious,
    observed: {initiation_day: 24, duration_day: 90, event_code: 1},
    clones: {
      initiate_within_grace: {clone_arm: 1, T_clone: 90, event_clone: 1, artificial_censored: 0, censor_period: null, last_uncensored_period: 9, period_trace: [{period_idx: 1, start_day: 0, end_day: 10, at_risk: true, stabilized_ipcw: 1.2, weight_meaning: '仅反映计算权重，非个体疗效'}]},
      never_initiate: {clone_arm: 0, T_clone: 20, event_clone: 0, artificial_censored: 1, censor_period: 3, censored_reason_zh: malicious, last_uncensored_period: 2, period_trace: []}
    }
  }
});
const rejected = context.renderCcwSubjectTimelineCard({ok: false, message: malicious});
process.stdout.write(JSON.stringify({card, rejected}));
"""
        run = subprocess.run([node, "-e", smoke, str(WIZARD_JS)], capture_output=True, text=True, check=True)
        rendered = json.loads(run.stdout)
        card = rendered["card"]
        self.assertIn(NOTICE, card)
        self.assertIn('data-lane="observed"', card)
        self.assertIn('data-lane="strategy-1"', card)
        self.assertIn('data-lane="strategy-0"', card)
        self.assertIn("返回总体诊断与对比曲线", card)
        self.assertIn("仅反映计算权重，非个体疗效", card)
        self.assertIn("&lt;img", card)
        self.assertNotIn("<img", card)
        self.assertNotIn("onerror=", card.replace("&lt;img src=x onerror=alert(1)&gt;", ""))
        rejected = rendered["rejected"]
        self.assertNotIn('data-lane="strategy-1"', rejected)
        self.assertIn("&lt;img", rejected)
        self.assertNotIn("<img", rejected)

    def test_subject_requests_drop_stale_and_mismatched_payloads(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js unavailable for delayed subject-response assertion")
        smoke = r"""
const fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const shaA = 'a'.repeat(64), shaB = 'b'.repeat(64), shaBad = 'c'.repeat(64);
const queue = [];
const context = {
  escHtml: s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'),
  paints: 0,
  STATE: {mode: 'simulated_cohort', simDesignMode: 'grace_period_ccw', ccwResult: null, ccwSubjectTimeline: null, ccwSubjectIndex: null},
  isCcwActive: function() { return context.STATE.mode === 'simulated_cohort' && context.STATE.simDesignMode === 'grace_period_ccw' && !!context.STATE.ccwResult; },
  invalidateDownstream() {},
  fetch(url) {
    return new Promise(resolve => {
      queue.push({url, resolve: body => resolve({ok: body.ok !== false, json: async () => body.payload})});
    });
  }
};
context.renderCcwStep4 = () => { context.paints += 1; };
context.renderCcwStep5 = () => { context.paints += 1; };
vm.createContext(context);
vm.runInContext(source, context);
context.renderCcwStep4 = () => { context.paints += 1; };
context.renderCcwStep5 = () => { context.paints += 1; };
function detail(runId, sha, sid) {
  return {
    synthetic_only: true, run_id: runId, protocol_sha256: sha, gate_status: 'blocked',
    grace_period_days: 60, max_followup_days: 180,
    subject: {
      subject_id: sid, fate: 'admin_censored', label_zh: sid,
      observed: {initiation_day: null, duration_day: 30, event_code: 0},
      clones: {
        initiate_within_grace: {clone_arm: 1, T_clone: 30, event_clone: 0, artificial_censored: 0, censor_period: null, last_uncensored_period: 3, period_trace: []},
        never_initiate: {clone_arm: 0, T_clone: 30, event_clone: 0, artificial_censored: 0, censor_period: null, last_uncensored_period: 3, period_trace: []}
      }
    }
  };
}
const oldRun = {run_id: 'oldrun', protocol_sha256: shaA};
const newRun = {run_id: 'newrun', protocol_sha256: shaB};
context.STATE.ccwResult = oldRun;
const stale = context.openCcwSubject('SYN-000001');
context.invalidateDownstream();
context.STATE.ccwResult = newRun;
context.STATE.ccwSubjectTimeline = 'KEEP_NEW';
const paintsAfterSwitch = context.paints;
queue[0].resolve({ok: true, payload: detail('oldrun', shaA, 'SYN-000001')});
stale.then(() => {
  if (context.STATE.ccwSubjectTimeline !== 'KEEP_NEW') throw new Error('stale run overwrote timeline');
  if (String(context.STATE.ccwSubjectTimeline).includes('data-lane')) throw new Error('stale run rendered lanes');
  if (context.paints !== paintsAfterSwitch) throw new Error('stale run repainted');
  context.STATE.ccwResult = newRun;
  const slow = context.openCcwSubject('SYN-000001');
  const fast = context.openCcwSubject('SYN-000002');
  const slowCall = queue[1];
  const fastCall = queue[2];
  fastCall.resolve({ok: true, payload: detail('newrun', shaB, 'SYN-000002')});
  return fast.then(() => {
    const kept = context.STATE.ccwSubjectTimeline;
    if (!kept.includes('SYN-000002') || !kept.includes('data-lane="strategy-1"')) throw new Error('fast subject missing');
    slowCall.resolve({ok: true, payload: detail('newrun', shaB, 'SYN-000001')});
    return slow.then(() => {
      if (context.STATE.ccwSubjectTimeline !== kept) throw new Error('slow subject overwrote fast subject');
      if (context.STATE.ccwSubjectTimeline.includes('>SYN-000001<') || context.STATE.ccwSubjectTimeline.includes('SYN-000001 ·')) throw new Error('slow subject visible');
      const mismatched = context.openCcwSubject('SYN-000114');
      queue[3].resolve({ok: true, payload: detail('oldrun', shaBad, 'SYN-000114')});
      return mismatched.then(() => {
        const rejected = context.STATE.ccwSubjectTimeline;
        if (!rejected.includes('已拒绝绘制单主体时间轴')) throw new Error('provenance rejection missing');
        if (rejected.includes('data-lane="strategy-1"')) throw new Error('mismatched payload rendered lanes');
        const wrongSha = context.openCcwSubject('SYN-000153');
        queue[4].resolve({ok: true, payload: detail('newrun', shaBad, 'SYN-000153')});
        return wrongSha.then(() => {
          if (context.STATE.ccwSubjectTimeline.includes('data-lane="strategy-1"')) throw new Error('wrong sha rendered lanes');
          process.stdout.write('ok');
        });
      });
    });
  });
}).catch(error => {
  console.error(error);
  process.exit(1);
});
"""
        run = subprocess.run([node, "-e", smoke, str(WIZARD_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr or run.stdout)
        self.assertEqual(run.stdout.strip(), "ok")

    def test_return_to_cohort_drops_inflight_subject_detail(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js unavailable for delayed subject-response assertion")
        smoke = r"""
const fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const sha = 'a'.repeat(64);
const queue = [];
const context = {
  escHtml: s => String(s ?? ''),
  paints: 0,
  STATE: {mode: 'simulated_cohort', simDesignMode: 'grace_period_ccw', ccwResult: {run_id: 'run-a', protocol_sha256: sha}, ccwSubjectTimeline: null, ccwSubjectIndex: {kept: true}},
  isCcwActive: function() { return context.STATE.mode === 'simulated_cohort' && context.STATE.simDesignMode === 'grace_period_ccw' && !!context.STATE.ccwResult; },
  fetch(url) {
    return new Promise(resolve => {
      queue.push({url, resolve: body => resolve({ok: body.ok !== false, json: async () => body.payload})});
    });
  }
};
vm.createContext(context);
vm.runInContext(source, context);
context.renderCcwStep4 = () => { context.paints += 1; };
context.renderCcwStep5 = () => { context.paints += 1; };
const pending = context.openCcwSubject('SYN-000001');
context.returnCcwCohortDiagnostics();
if (context.STATE.ccwSubjectTimeline !== null) throw new Error('return did not close timeline');
if (context.STATE.ccwSubjectIndex.kept !== true) throw new Error('return cleared the subject index');
const paintsAfterReturn = context.paints;
queue[0].resolve({ok: true, payload: {
  synthetic_only: true, run_id: 'run-a', protocol_sha256: sha, gate_status: 'blocked',
  grace_period_days: 60, max_followup_days: 180,
  subject: {
    subject_id: 'SYN-000001', fate: 'admin_censored', label_zh: 'SYN-000001',
    observed: {initiation_day: null, duration_day: 30, event_code: 0},
    clones: {
      initiate_within_grace: {clone_arm: 1, T_clone: 30, event_clone: 0, artificial_censored: 0, censor_period: null, last_uncensored_period: 3, period_trace: []},
      never_initiate: {clone_arm: 0, T_clone: 30, event_clone: 0, artificial_censored: 0, censor_period: null, last_uncensored_period: 3, period_trace: []}
    }
  }
}});
pending.then(() => {
  if (context.STATE.ccwSubjectTimeline !== null) throw new Error('late detail reopened timeline');
  if (context.paints !== paintsAfterReturn) throw new Error('late detail repainted');
  process.stdout.write('ok');
}).catch(error => { console.error(error); process.exit(1); });
"""
        run = subprocess.run([node, "-e", smoke, str(WIZARD_JS)], capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr or run.stdout)
        self.assertEqual(run.stdout.strip(), "ok")

    def test_positive_four_fates_match_clone_and_censor(self):
        resp = self._run({})
        self.assertEqual(resp.status_code, 200, resp.text[:800])
        created = resp.json()
        self.assertEqual(created["seed"], 20261130)
        self.assertTrue(created["synthetic_only"])
        self.assertEqual(created["non_counterfactual_notice"], NOTICE)
        self.assertIn("ccw_subject_trajectories.json", created["available_artifacts"])
        run_id = created["run_id"]
        protocol_sha = created["protocol_sha256"]
        index = self.client.get(f"/api/v1/tte/ccw/{run_id}/subjects", headers=self.auth)
        self.assertEqual(index.status_code, 200, index.text[:500])
        body = index.json()
        self.assertTrue(body["synthetic_only"])
        self.assertEqual(body["non_counterfactual_notice"], NOTICE)
        self.assertEqual(body["gate_status"], "passed")
        self.assertTrue(body["effect_estimates_omitted"])
        for key in EFFECT_KEYS:
            self.assertNotIn(key, body)
        present = {item["fate"]: item["subject_id"] for item in body["archetypes"]}
        self.assertEqual(set(present), set(FATES))

        run_dir = self.service.runner._path(run_id)
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        trajectory_path = run_dir / "ccw_subject_trajectories.json"
        digest = hashlib.sha256(trajectory_path.read_bytes()).hexdigest()
        self.assertEqual(manifest["output_sha256"]["ccw_subject_trajectories.json"], digest)
        clones, attrition = clone_and_censor(run_dir / "cohort.csv", run_dir / "normalized_protocol.json")
        self.assertEqual(
            body["attrition_conservation"]["artificially_censored_at_grace_end"],
            attrition["strategy_1_initiate_within_grace"]["artificially_censored_at_grace_end"],
        )
        self.assertEqual(
            body["attrition_conservation"]["artificially_censored_within_grace"],
            attrition["strategy_0_never_initiate"]["artificially_censored_within_grace"],
        )

        for fate, subject_id in present.items():
            detail = self.client.get(
                f"/api/v1/tte/ccw/{run_id}/subjects/{subject_id}",
                headers=self.auth,
                params={"protocol_sha256": protocol_sha},
            )
            self.assertEqual(detail.status_code, 200, detail.text[:500])
            payload = detail.json()
            self.assertEqual(payload["subject"]["fate"], fate)
            self.assertTrue(payload["effect_estimates_omitted"])
            self.assertNotIn("单患者个体获益差值", json.dumps(payload, ensure_ascii=False))
            for key in EFFECT_KEYS:
                self.assertNotIn(key, payload)
            observed = payload["subject"]["observed"]
            row = clones[(clones.subject_id == subject_id) & (clones.clone_arm == 0)].iloc[0]
            self.assertEqual(_canon(observed["initiation_day"]), _canon(row["initiation_day"]))
            self.assertEqual(_canon(observed["duration_day"]), _canon(row["duration_day"]))
            self.assertEqual(_canon(observed["event_code"]), _canon(row["event_code"]))
            for arm, strategy in ((0, "never_initiate"), (1, "initiate_within_grace")):
                source_row = clones[(clones.subject_id == subject_id) & (clones.clone_arm == arm)].iloc[0]
                served = payload["subject"]["clones"][strategy]
                for field in CLONE_FIELDS:
                    self.assertEqual(_canon(served[field]), _canon(source_row[field]), f"{subject_id} {strategy} {field}")

        alias = self.client.get(
            f"/api/v1/tte/ccw/runs/{run_id}/subject-trajectories",
            headers=self.auth,
            params={"subject_id": present["initiated_within_grace"]},
        )
        self.assertEqual(alias.status_code, 200)
        self.assertEqual(alias.json()["subject"]["subject_id"], present["initiated_within_grace"])

    def test_negative_missing_subject_bad_provenance_and_invalid_grace(self):
        created = self._run({}).json()
        run_id = created["run_id"]
        missing = self.client.get(f"/api/v1/tte/ccw/{run_id}/subjects/SYN-999999", headers=self.auth)
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["code"], "SUBJECT_TRAJECTORY_NOT_FOUND")
        self.assertNotIn("subject", missing.json())
        bad_hash = self.client.get(
            f"/api/v1/tte/ccw/{run_id}/subjects/SYN-000001",
            headers=self.auth,
            params={"protocol_sha256": "0" * 64},
        )
        self.assertEqual(bad_hash.status_code, 422)
        self.assertEqual(bad_hash.json()["code"], "PROTOCOL_SHA256_MISMATCH")
        self.assertNotIn("subject", bad_hash.json())
        for data in ({"grace_period_days": 0}, {"grace_period_days": -10}, {"grace_period_days": 65}):
            blocked = self._run(data)
            self.assertIn(blocked.status_code, (400, 422))
            self.assertEqual(blocked.json()["code"], "INVALID_TIMELINE_WINDOW")
            self.assertNotIn("run_id", blocked.json())
        source = WIZARD_JS.read_text(encoding="utf-8")
        self.assertIn("已拒绝绘制", source)

    def test_negative_non_synthetic_and_cross_user_isolation(self):
        created = self._run({}, headers=self.zhang)
        self.assertEqual(created.status_code, 200, created.text[:800])
        run_id = created.json()["run_id"]
        subject_url = f"/api/v1/tte/ccw/{run_id}/subjects/SYN-000001"
        for url, params in (
            (f"/api/v1/tte/ccw/{run_id}/subjects/PAT-001", None),
            (subject_url, {"source_mode": "user_cohort"}),
            (subject_url, {"project_mode": "user_cohort"}),
            (subject_url, {"session_id": "user-session"}),
            (f"/api/v1/tte/ccw/{run_id}/subjects/not-synthetic", None),
        ):
            response = self.client.get(url, headers=self.zhang, params=params)
            self.assertIn(response.status_code, (403, 422), response.text[:400])
            self.assertEqual(response.json()["code"], "SYNTHETIC_ONLY_VIOLATION")
            self.assertNotIn("subject", response.json())
        foreign = self.client.get(subject_url, headers=self.lisi)
        self.assertEqual(foreign.status_code, 404)
        self.assertEqual(foreign.json()["code"], "RUN_NOT_FOUND")
        anonymous = self.client.get(subject_url)
        self.assertEqual(anonymous.status_code, 401)
        basic_cross = self.client.get(subject_url, headers=self.auth)
        self.assertEqual(basic_cross.status_code, 404)

    def test_negative_weight_gate_hides_estimates_and_rollback_freezes_files(self):
        blocked = self._run({"diagnostic_gates": {"max_pre_truncation_weight": 1.01}})
        self.assertEqual(blocked.status_code, 200, blocked.text[:800])
        created = blocked.json()
        self.assertEqual(created["gate_status"], "blocked")
        self.assertIn("PRE_TRUNCATION_WEIGHT_EXCEEDED", [item["code"] for item in created["gate_failures"]])
        self.assertIsNone(created["ccw_estimates"])
        run_id = created["run_id"]
        index = self.client.get(f"/api/v1/tte/ccw/{run_id}/subjects", headers=self.auth)
        self.assertEqual(index.status_code, 200, index.text[:500])
        self.assertEqual(index.json()["gate_status"], "blocked")
        self.assertFalse(index.json()["weights_included"])
        self.assertTrue(index.json()["effect_estimates_omitted"])
        subject_id = index.json()["archetypes"][0]["subject_id"]
        detail = self.client.get(f"/api/v1/tte/ccw/{run_id}/subjects/{subject_id}", headers=self.auth)
        self.assertEqual(detail.status_code, 200, detail.text[:500])
        encoded = json.dumps(detail.json(), ensure_ascii=False)
        self.assertNotIn("stabilized_ipcw", encoded)
        self.assertNotIn("ccw_rd", encoded)
        self.assertIn("T_clone", encoded)
        self.assertIn("artificial_censored", encoded)
        for key in EFFECT_KEYS:
            self.assertNotIn(key, detail.json())

        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_WIZARD_CCW": "0"}):
            closed = self.client.get(f"/api/v1/tte/ccw/{run_id}/subjects", headers=self.auth)
            self.assertEqual(closed.status_code, 503)
            self.assertEqual(closed.json()["code"], "WIZARD_CCW_FEATURE_DISABLED")
            home = self.client.get("/", headers=self.auth)
            self.assertNotIn("btn-enter-wizard-ccw", home.text)
            self.assertNotIn('data-ccw-subject-explorer="4"', home.text)
            self.assertNotIn('data-ccw-subject-explorer="5"', home.text)

        frozen_sha256 = {
            "v1-codebase.ipynb": "eecb5a577512e21dd099f4710815008abb9c705f343746cd4eab199fcedce773",
            "environment.yml": "22f7c435f9858d907d292826c24eeb5b04aa6500d9afe149a4d26d667d307b2e",
            "emulatrx_tte/ccw.py": "627c60649dfc7b7879ecf732590313a565fb12b0fe6dc03e98dbc7c8f9072b1e",
        }
        for frozen, baseline_digest in frozen_sha256.items():
            self.assertEqual(hashlib.sha256((ROOT / frozen).read_bytes()).hexdigest(), baseline_digest)


if __name__ == "__main__":
    unittest.main()
