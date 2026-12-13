"""Synthetic contract tests, not experimental observations."""

import copy
import unittest

import numpy as np

from advoice.capacity import run as e


class ExpansionTests(unittest.TestCase):
    def test_progression_is_not_disease_stage(self):
        order, classes = e.endpoint(
            "ADReSSo_2021_progression", ["no_decline", "decline"]
        )
        self.assertEqual(order, ("no_decline", "decline"))
        self.assertEqual(classes, order)
        self.assertNotIn("AD", e.instructions("ADReSSo_2021_progression", "direct", {}))

    def test_disease_binary_retains_fixed_three_class_order(self):
        order, classes = e.endpoint("IAEAV", ["HC", "AD"])
        self.assertEqual(order, ("HC", "MCI", "AD"))
        np.testing.assert_allclose(
            e.probabilities([0.7, 0, 0.3], order, classes), [0.7, 0, 0.3]
        )
        with self.assertRaises(ValueError):
            e.probabilities([0.5, 0.1, 0.4], order, classes)

    def test_progression_has_two_probabilities(self):
        p = e.probabilities(
            [0.7, 0.3], ("no_decline", "decline"), ("no_decline", "decline")
        )
        np.testing.assert_allclose(p, [0.7, 0.3])
        self.assertEqual(
            e.response_schema(2)["properties"]["probabilities"]["maxItems"], 2
        )

    def test_unknown_and_unavailable_citations_rejected(self):
        value = {
            "probabilities": [0.6, 0, 0.4],
            "support_ids": ["wrong"],
            "counter_ids": [],
            "sufficiency": "limited",
        }
        with self.assertRaises(ValueError):
            e.validate(value, "framework", ["e1"], e.legacy.ORDER, ["HC", "AD"])

    def test_development_shrinks_for_small_cohorts_not_test_size(self):
        self.assertEqual(e.development_count([5, 9]), 5)
        self.assertEqual(e.development_count([40, 41]), 8)
        with self.assertRaises(ValueError):
            e.development_count([1, 7])

    def test_zero_weight_and_two_class_pool(self):
        a = np.array([[0.7, 0.3], [0.2, 0.8]])
        b = np.array([[0.1, 0.9], [0.7, 0.3]])
        np.testing.assert_allclose(e.pool(a, b, 0), a, atol=1e-14)
        np.testing.assert_allclose(e.pool(a, b, 1), b, atol=1e-14)

    def test_prompts_exclude_supervised_probability_and_label(self):
        row = {
            "dataset": "IAEAV",
            "packet": {"state_cards": []},
            "plain": {"transcripts": []},
            "baseline": [0.5, 0, 0.5],
            "development_label": "HC",
            "subject_id": "secret",
        }
        before = copy.deepcopy(row)
        _instruction, payload = e.request_text(row, "framework", {})
        self.assertNotIn("baseline", payload)
        self.assertNotIn("secret", payload)
        self.assertEqual(row, before)

    def test_failure_fallback_not_silently_removed(self):
        base = np.array([0.6, 0.4])
        p, fallback = e.event_probability({"status": "failed"}, base)
        self.assertTrue(fallback)
        np.testing.assert_equal(p, base)

    def test_accepted_probabilities_are_normalized_before_scoring(self):
        event = {"status": "ok", "output": {"probabilities": [0.4951, 0, 0.5]}}
        p, fallback = e.event_probability(event, np.array([0.5, 0, 0.5]))
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertFalse(fallback)

    def test_relative_transcript_paths_resolve_against_data_root(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import pandas as pd

        with TemporaryDirectory() as d:
            data = pd.DataFrame({"transcript_path": ["private/sample.txt", "", None]})
            result = e.resolve_transcript_paths(data, Path(d))
            self.assertEqual(
                result.transcript_path.iloc[0], str(Path(d) / "private/sample.txt")
            )
            self.assertEqual(result.transcript_path.iloc[1], "")
            self.assertTrue(pd.isna(result.transcript_path.iloc[2]))

    def test_scoring_is_cache_only(self):
        self.assertFalse(e.scoring_may_call_api())

    def test_progression_excludes_transcripts_without_patient_role(self):
        import pandas as pd

        data = pd.DataFrame({"case_id": ["a", "b"], "text": ["patient", "mixed"]})
        masked = e.mask_progression_transcripts(data, {"a"})
        self.assertEqual(masked.text.tolist(), ["patient", ""])
        self.assertEqual(data.text.tolist(), ["patient", "mixed"])

    def test_restricted_egress_needs_explicit_receipt(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            self.assertFalse(e.egress_allowed("ADReSS_2020", Path(d) / "absent.json"))
            self.assertTrue(
                e.egress_allowed("PREPARE_DrivenData", Path(d) / "absent.json")
            )

    def test_circuit_breaker_drains_issued_requests(self):
        import json
        import time
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        rows = [{"case_id": str(i), "split": "development"} for i in range(40)]
        with TemporaryDirectory() as d:
            root = Path(d)

            def path(row, model, arm, skills):
                return root / "private" / f"{row['case_id']}_{model}.json", "fixture"

            def call(row, model, arm, skills):
                time.sleep(0.002)
                event = {
                    "dataset": "IAEAV",
                    "case_id": row["case_id"],
                    "requested_model": model,
                    "status": "failed",
                    "http_status": 503,
                    "error_type": "APIStatusError",
                }
                e.legacy.save(path(row, model, arm, skills)[0], event)
                return event

            with (
                patch.object(e, "OUT", root),
                patch.object(e, "load_frozen", return_value=({}, rows, {})),
                patch.object(e, "event_path", side_effect=path),
                patch.object(e, "call_one", side_effect=call),
                self.assertRaises(RuntimeError),
            ):
                e.inference(["IAEAV"])
            cached = list((root / "private").glob("*.json"))
            logged = (root / "calls.jsonl").read_text().splitlines()
            status = json.loads((root / "status.json").read_text())
            self.assertEqual(len(cached), len(logged))
            self.assertEqual(status["done"], len(logged))
            self.assertEqual(status["issued_this_session"], len(logged))


if __name__ == "__main__":
    unittest.main()
