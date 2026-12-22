import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from api.json.adapter import (CanonicalJsonVfInfoAdapter)
from api.common import (VfInfoValidationError)
from api.json.serialization import (canonical_vf_info_to_dict)
from api.json.adapter import _canonical_schema_validator
from api.input_api import InputAPI
from api.common.schema import SUPPORTED_SCHEMA_VERSIONS


class CanonicalJsonVfInfoAdapterTest(unittest.TestCase):
    def setUp(self):
        self.fixtures = Path(__file__).resolve().parents[1] / "VFtest/canonical/fixtures"
        self.root = Path(__file__).parents[1]

    def test_input_api_loads_and_validates_canonical_json(self):
        vf_info = InputAPI.load_json(
            self.fixtures / "v1_valid_loop.json"
        )

        self.assertEqual(vf_info.schema_version, 1)
        self.assertEqual(vf_info.context[0].loop_id, "loop.row")

    def test_operand_type_is_resolved_from_value_table(self):
        payload = json.loads((self.fixtures / "v1_valid_loop.json").read_text())
        load = payload["context"][0]["body"][0]
        load["inputs"][0]["dtype"] = "fp32"
        vf = CanonicalJsonVfInfoAdapter.from_payload(payload)
        encoded = canonical_vf_info_to_dict(vf)
        load = encoded["context"][0]["body"][0]
        self.assertEqual(load["form"], "fp32")
        for operand in load["inputs"] + load["outputs"]:
            self.assertNotIn("dtype", operand)
            self.assertEqual(encoded["values"][operand["value_id"]]["dtype"], "fp32")

    def test_canonical_serialization_round_trip(self):
        vf_info = InputAPI.load_json(self.fixtures / "v1_valid_loop.json")
        restored = CanonicalJsonVfInfoAdapter.from_payload(
            canonical_vf_info_to_dict(vf_info)
        )
        self.assertEqual(restored, vf_info)


    def test_semantically_invalid_payload_exposes_validator_diagnostics(self):
        with self.assertRaises(VfInfoValidationError) as raised:
            CanonicalJsonVfInfoAdapter.load(
                self.fixtures / "v1_invalid_loop_scope.json"
            )

        self.assertEqual(
            {item.code for item in raised.exception.diagnostics},
            {"loop_back_edge_out_of_scope"},
        )

    def test_missing_required_fields_expose_schema_diagnostic(self):
        with self.assertRaises(VfInfoValidationError) as raised:
            CanonicalJsonVfInfoAdapter.from_payload({"schema_version": 1})

        self.assertEqual(
            {item.code for item in raised.exception.diagnostics},
            {"canonical_json_schema_error"},
        )

    def test_invalid_json_exposes_source_location(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text('{"schema_version": 1,', encoding="utf-8")

            with self.assertRaises(VfInfoValidationError) as raised:
                CanonicalJsonVfInfoAdapter.load(path)

        diagnostic = raised.exception.diagnostics[0]
        self.assertEqual(diagnostic.code, "canonical_json_syntax_error")
        self.assertEqual(diagnostic.location.line, 1)
        self.assertEqual(diagnostic.location.source, str(path))

    def test_root_array_is_rejected(self):
        with self.assertRaises(VfInfoValidationError) as raised:
            CanonicalJsonVfInfoAdapter.from_payload([])  # type: ignore[arg-type]

        self.assertEqual(
            raised.exception.diagnostics[0].code,
            "canonical_payload_decode_error",
        )

    def _valid_payload(self):
        path = self.fixtures / "v1_valid_loop.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_unknown_top_level_field_is_rejected_by_shared_schema(self):
        payload = self._valid_payload()
        payload["unexpected"] = True

        with self.assertRaises(VfInfoValidationError) as raised:
            CanonicalJsonVfInfoAdapter.from_payload(payload)

        diagnostic = raised.exception.diagnostics[0]
        self.assertEqual(diagnostic.code, "canonical_json_schema_error")
        self.assertEqual(diagnostic.location.path, "$")
        self.assertEqual(diagnostic.context["validator"], "additionalProperties")

    def test_unknown_instruction_field_is_rejected_by_shared_schema(self):
        payload = self._valid_payload()
        instruction = payload["context"][0]["body"][0]
        instruction["unexpected"] = True

        with self.assertRaises(VfInfoValidationError) as raised:
            CanonicalJsonVfInfoAdapter.from_payload(payload)

        self.assertEqual(
            {item.code for item in raised.exception.diagnostics},
            {"canonical_json_schema_error"},
        )

    def test_removed_dependencies_field_is_rejected(self):
        for kind in ("instruction", "membar"):
            for dependencies in ([], [{"producer_node_id": "inst.load", "kind": "memory"}]):
                with self.subTest(kind=kind, dependencies=dependencies):
                    payload = self._valid_payload()
                    if kind == "instruction":
                        node = payload["context"][0]["body"][0]
                    else:
                        node = {"kind": "membar", "instruction_id": "barrier.removed", "barrier": "VST_VLD"}
                        payload["context"].append(node)
                    node["dependencies"] = dependencies
                    with self.assertRaises(VfInfoValidationError) as raised:
                        CanonicalJsonVfInfoAdapter.from_payload(payload)
                    self.assertEqual(
                        {item.code for item in raised.exception.diagnostics},
                        {"canonical_json_schema_error"},
                    )

    def test_missing_jsonschema_only_disables_canonical_json_loading(self):
        missing = ModuleNotFoundError("No module named 'jsonschema'")
        missing.name = "jsonschema"
        _canonical_schema_validator.cache_clear()
        try:
            with mock.patch(
                "api.json.adapter.import_module",
                side_effect=missing,
            ):
                builder = InputAPI.new_builder()
                self.assertIsNotNone(builder)
                with self.assertRaisesRegex(
                    RuntimeError,
                    "optional 'jsonschema' package",
                ):
                    CanonicalJsonVfInfoAdapter.from_payload(self._valid_payload())
        finally:
            _canonical_schema_validator.cache_clear()

    def test_regression_manifest_references_only_canonical_fixtures(self):
        manifest = json.loads(
            (
                self.root
                / "regression_suite/cases/cost_model_regression_cases.json"
            ).read_text(encoding="utf-8")
        )
        trace_paths = {
            str(case["trace"])
            for case in manifest["cases"]
            if case.get("kind", "simulate") == "simulate"
        }
        self.assertTrue(trace_paths)
        for trace in trace_paths:
            self.assertIn("VFtest/canonical/", trace)
            vf_info = InputAPI.load_json(self.root / trace)
            self.assertIn(vf_info.schema_version, SUPPORTED_SCHEMA_VERSIONS)


if __name__ == "__main__":
    unittest.main()
