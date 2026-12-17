import hashlib
import json
import unittest
from pathlib import Path

from research.engine.protocol import learning_rates, validate_public_result, select_validation
from research.mnist import calibration
from research.mnist import replay


class ProtocolChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.anchor = calibration.calibrate_anchor(55000, replay.source())

    def test_archived_source_and_accountant_identity(self):
        self.assertEqual(replay.sha(replay.HERE / "archived_training_function.py"),
                         "e556e089f817aeaf5e9663573dfd7ce034ec9ac1a6f7f89b51637dc448eae1bb")
        self.assertEqual(replay.sha(replay.HERE.parent / "engine/finite_accounting.py"),
                         "3b46924c5344313aa4454cf73286cd8b776b80198897c55bf278571dca9115e5")

    def test_anchor_and_fixed_noise_transfer_are_certified(self):
        a = self.anchor
        self.assertTrue(a["certificate"]["verified"])
        self.assertLessEqual(a["certificate"]["epsilon_upper_float_rounded_up"], .05)
        t = calibration.transfer(a, "0.2")
        self.assertEqual([p["B"] for p in t["phases"]], [5768, 1845, 5768])
        self.assertTrue(t["certificate"]["verified"])
        self.assertLessEqual(t["certificate"]["epsilon_upper_float_rounded_up"], .2)
        for old, new in zip(a["phases"], t["phases"]):
            for field in ("C", "T", "theta", "m", "k"):
                self.assertEqual(new[field], old[field])
        self.assertAlmostEqual(t["phases"][0]["sG"],
                               1 / (12 * 5768 * a["phases"][0]["theta"]))

    def test_optimizer_lr_rules_differ(self):
        self.assertEqual(learning_rates(.001, 256, 1024, "sgd")[3]["lr"], .004)
        self.assertEqual(learning_rates(.001, 256, 1024, "adam")[3]["lr"], .001)

    def test_historical_rows_are_not_fresh(self):
        data = json.loads((replay.HERE.parent / "stored/historical_mnist.json").read_text())
        self.assertEqual(data["status"], "historical_reported_unverified_here")
        self.assertEqual(len(data["rows"]), 10)
        self.assertIsNone(data["rows"][0]["gaussian"])

    def test_private_rng_material_is_rejected_from_public_results(self):
        row = {"status": "completed", "split": "validation", "accuracy_percent": 91,
               "config_sha256": "a" * 64, "run_id": "r1", "epsilon": .2,
               "accounted_epsilon_upper": .1999, "steps": 2, "evaluation_count": 8,
               "privacy_key": "schedule", "mechanism": "plrvo", "optimizer": "sgd",
               "lr": .001, "public_init_seed": 1}
        self.assertTrue(validate_public_result(row))
        row["rng_state"] = "secret"
        with self.assertRaises(ValueError):
            validate_public_result(row)

    def test_replicated_validation_selection_and_mixed_schedule_rejection(self):
        base = {"status": "completed", "split": "validation", "epsilon": .2,
                "accounted_epsilon_upper": .1999, "steps": 2, "evaluation_count": 8,
                "privacy_key": "schedule", "mechanism": "plrvo", "optimizer": "sgd",
                "config_sha256": "a" * 64}
        rows = [{**base, "run_id": f"r{i}", "public_init_seed": i,
                 "lr": lr, "accuracy_percent": acc}
                for i, (lr, acc) in enumerate(((.001, 88), (.001, 90), (.002, 91), (.002, 92)))]
        self.assertEqual(select_validation(rows)["selected_lr"], .002)
        rows[3]["privacy_key"] = "different"
        with self.assertRaises(ValueError):
            select_validation(rows)


if __name__ == "__main__":
    unittest.main()
