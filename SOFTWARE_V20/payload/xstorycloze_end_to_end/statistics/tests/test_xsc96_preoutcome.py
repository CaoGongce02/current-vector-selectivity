import copy
import hashlib
import importlib.util
import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


analysis = load_module("xsc96_analysis_v1", ROOT / "scripts" / "xsc96_analysis_v1.py")
artifact = load_module("verify_artifact_v1", ROOT / "scripts" / "verify_artifact_v1.py")


def digest(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def final_contract():
    cohorts = {"HET-3": ["h1", "h2", "h3"], "Qwen-aligned": ["q1", "q2", "q3"]}
    paths = []
    for cohort, models in cohorts.items():
        for sender in models:
            for receiver in models:
                if sender != receiver:
                    paths.append({"cohort": cohort, "path": f"{sender}_to_{receiver}", "sender_model": sender, "receiver_model": receiver})
    return {
        "schema": "synthetic_final_contract",
        "status": "COORDINATOR_FROZEN_FINAL_SCIENTIFIC_CONTRACT",
        "release_authority_sha256": analysis.RELEASE_AUTHORITY_SHA256,
        "target_story_count": 96,
        "arms": list(analysis.ARMS),
        "cohorts": [{"name": "HET-3", "models": cohorts["HET-3"]}, {"name": "Qwen-aligned", "models": cohorts["Qwen-aligned"]}],
        "directed_paths": paths,
        "presentation_swap_ids": ["swap_A", "swap_B"],
        "readout_repetition_ids": ["readout_1"],
        "gate_contract": {"cohort_min_margin": 0.10, "interaction_min_absolute_margin": 0.10, "threshold_neighborhood": [0.05, 0.10, 0.15]},
    }


def arm(margin, correct, raw, scale, final, prompt):
    return {"gold_candidate_margin": margin, "correct": correct, "decided": True, "raw_norm": raw, "rescale_factor": scale, "final_norm": final, "hook_fire_count": 1, "prompt_token_sha256": prompt}


def synthetic_inputs():
    contract = final_contract()
    rows = []
    for story_index in range(96):
        story = f"story_{story_index:03d}"
        for path_info in contract["directed_paths"]:
            cohort, path = path_info["cohort"], path_info["path"]
            effect = (0.14 + 0.001 * story_index) if cohort == "HET-3" else (0.10 + 0.0005 * story_index)
            for swap in contract["presentation_swap_ids"]:
                prompt = digest(story, path, swap)
                donor = -0.05 + (0.01 if swap == "swap_B" else 0.0)
                rows.append({
                    "schema": analysis.ROW_SCHEMA,
                    "run_id": "synthetic_xsc96",
                    "story_id": story,
                    "cohort": cohort,
                    "sender_model": path_info["sender_model"],
                    "receiver_model": path_info["receiver_model"],
                    "directed_path": path,
                    "presentation_swap_id": swap,
                    "readout_repetition_id": "readout_1",
                    "official_label_sha256": digest("labels"),
                    "official_evaluator_id": "synthetic_official_xstorycloze_evaluator",
                    "candidate_order_sha256": digest("candidate", story, swap),
                    "answer_position_randomized": True,
                    "target_norm": 10.0,
                    "arms": {
                        "exact_zero": arm(-0.2, False, 0.0, 0.0, 0.0, prompt),
                        "generic_only": arm(donor + 0.01, False, 5.0, 2.0, 10.0, prompt),
                        "current": arm(donor + effect, True, 5.0, 2.0, 10.0, prompt),
                        "matched_donor": arm(donor, False, 4.0, 2.5, 10.0, prompt),
                    },
                })
    assignment = [{"target_story_id": f"story_{i:03d}", "donor_story_id": f"donor_{i:03d}"} for i in range(96)]
    return contract, rows, assignment


class XStoryClozeAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract, cls.rows, cls.assignment = synthetic_inputs()
        cls.final = analysis.validate_final_contract(cls.contract, {"unused": True})
        cls.result = analysis.analyze_rows(copy.deepcopy(cls.rows), cls.final, copy.deepcopy(cls.assignment))

    def test_known_primary_effects_and_shared_family(self):
        summary = self.result["summary"]
        values = summary["primary_family"]["contrasts"]
        self.assertEqual(summary["status"], "COMPLETE")
        self.assertEqual(summary["primary_family"]["family_size"], 3)
        self.assertEqual(summary["cell_family"]["family_size"], 12)
        self.assertEqual(summary["statistics"]["draws"], 10000)
        self.assertEqual(summary["statistics"]["seed"], 2026080303)
        self.assertAlmostEqual(values["HET_current_minus_matched_donor"]["mean"], 0.1875, places=12)
        self.assertAlmostEqual(values["Qwen_current_minus_matched_donor"]["mean"], 0.12375, places=12)
        self.assertAlmostEqual(values["HET_minus_Qwen_interaction"]["mean"], 0.06375, places=12)
        self.assertEqual(summary["decision"]["branch"], "both_cohorts_positive")
        for value in values.values():
            self.assertIn(value["direction_of_interval"], {"positive", "negative", "crosses_zero"})
            self.assertEqual(value["n_stories"], 96)

    def test_dependency_proof_and_behavior_present(self):
        summary = self.result["summary"]
        self.assertTrue(summary["assignment_dependency_proof"]["target_donor_disjoint"])
        self.assertFalse(summary["assignment_dependency_proof"]["donor_reuse"])
        for cohort in ("HET-3", "Qwen-aligned"):
            self.assertIn("paired_accuracy_difference", summary["behavior"][cohort])
            self.assertIn("current_correct_donor_incorrect", summary["behavior"][cohort])
            self.assertIn("matched_donor_coverage", summary["behavior"][cohort])
        self.assertEqual(len(self.result["forest_rows"]), 12)
        self.assertEqual(len(self.result["per_story_primary"]), 96)

    def test_independent_artifact_verifier(self):
        receipt = artifact.verify_analysis(copy.deepcopy(self.rows), self.contract, copy.deepcopy(self.assignment), self.result["summary"], self.result["forest_rows"])
        self.assertEqual(receipt["status"], "PASS")
        self.assertEqual(receipt["primary_family_size"], 3)
        self.assertEqual(receipt["cell_family_size"], 12)

    def test_independent_verifier_detects_tampering(self):
        tampered = copy.deepcopy(self.result)
        tampered["summary"]["primary_family"]["contrasts"]["HET_current_minus_matched_donor"]["mean"] += 0.001
        receipt = artifact.verify_analysis(self.rows, self.contract, self.assignment, tampered["summary"], tampered["forest_rows"])
        self.assertEqual(receipt["status"], "FAIL")
        self.assertFalse(receipt["checks"]["primary_HET_current_minus_matched_donor"])

    def test_duplicate_and_missing_rows_fail_closed(self):
        duplicate = copy.deepcopy(self.rows); duplicate.append(copy.deepcopy(duplicate[0]))
        with self.assertRaisesRegex(ValueError, "row count|duplicate"):
            analysis.validate_rows(duplicate, self.final)
        with self.assertRaisesRegex(ValueError, "row count"):
            analysis.validate_rows(self.rows[:-1], self.final)

    def test_nonfinite_and_unrandomized_fail_closed(self):
        broken = copy.deepcopy(self.rows); broken[0]["arms"]["current"]["gold_candidate_margin"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            analysis.validate_rows(broken, self.final)
        broken = copy.deepcopy(self.rows); broken[0]["answer_position_randomized"] = False
        with self.assertRaisesRegex(ValueError, "randomization"):
            analysis.validate_rows(broken, self.final)

    def test_guardrail_retains_rows_but_invalidates_promotion(self):
        broken = copy.deepcopy(self.rows); broken[0]["arms"]["current"]["final_norm"] = 9.0
        result = analysis.analyze_rows(broken, self.final, self.assignment)
        self.assertEqual(result["summary"]["status"], "INVALID_GUARDRAIL_FAILURE")
        self.assertFalse(result["summary"]["terminal_promotion_eligible"])

    def test_assignment_reuse_fails_closed(self):
        broken = copy.deepcopy(self.assignment); broken[1]["donor_story_id"] = broken[0]["donor_story_id"]
        with self.assertRaisesRegex(ValueError, "reuse"):
            analysis.validate_assignment(broken, [f"story_{i:03d}" for i in range(96)])
        with self.assertRaisesRegex(ValueError, "reuse"):
            artifact.independent_assignment(broken, [f"story_{i:03d}" for i in range(96)])

    def test_pending_or_wrong_release_fails_before_outcome(self):
        with self.assertRaisesRegex(ValueError, "not released"):
            analysis.validate_release_before_outcome({"schema": "iicp_xsc96_role_c_outcome_handoff_release_v1", "status": "PENDING"})
        with self.assertRaisesRegex(ValueError, "authority"):
            artifact.validate_release({"schema": "iicp_xsc96_role_c_outcome_handoff_release_v1", "status": "XSC96_ROLE_C_OUTCOME_HANDOFF_RELEASE", "release_coordinator": "wrong", "release_authority_sha256": analysis.RELEASE_AUTHORITY_SHA256})

    def test_independent_verifier_rejects_unfrozen_final_contract(self):
        broken = copy.deepcopy(self.contract); broken["status"] = "PENDING"
        with self.assertRaisesRegex(ValueError, "final contract status"):
            artifact.verify_analysis(self.rows, broken, self.assignment, self.result["summary"], self.result["forest_rows"])


if __name__ == "__main__":
    unittest.main()
