import json
import tempfile
import unittest
from pathlib import Path

from tools.run_cost_model_regression import ROOT, _load_json, _load_suite, _run_suite


class RegressionInputTests(unittest.TestCase):
    suite = ROOT / "regression_suite/cases/all_inputs.json"

    def test_manifest_partitions_and_reference_cycles(self):
        cases = _load_suite(self.suite)["cases"]
        baseline = _load_json(self.suite.with_name("baseline_all_inputs.json"))["cases"]
        self.assertEqual(set(baseline), {case["id"] for case in cases})
        for case in cases:
            path = Path(case["trace"])
            category = case["input_type"]
            self.assertEqual(path.parts[:2], ("VFtest", category))
            self.assertEqual(path.suffix, ".cce" if category == "cce" else ".json")
            self.assertTrue((ROOT / path).is_file(), path)
            saved = baseline[case["id"]]
            self.assertEqual(saved["input_type"], category)
            self.assertEqual(saved.get("cce_vf_end"), case.get("cce_vf_end"))

    def test_each_input_path_can_run(self):
        with tempfile.TemporaryDirectory() as directory:
            for category in ("cce", "json", "canonical"):
                suite = _load_suite(self.suite, category)
                self.assertTrue(all(c["input_type"] == category for c in suite["cases"]))
                case = next(c for c in suite["cases"] if c["tier"] == "smoke")
                result = _run_suite({"cases": [case]}, Path(directory), "smoke")
                self.assertGreater(result["cases"][case["id"]]["vf_end"], 0)

    def test_duplicate_ids_cannot_overwrite_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            path.write_text(json.dumps({"cases": [{"id": "same"}, {"id": "same"}]}))
            with self.assertRaisesRegex(ValueError, "Duplicate regression case"):
                _load_suite(path)
