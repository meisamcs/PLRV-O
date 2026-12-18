"""Synthetic schema fixtures; these are not CIFAR accuracy measurements."""
import copy
import unittest

from research.cifar.result_bridge import OPTIMIZER, SCHEMA, normalize
from research.engine import declaration, protocol


class CifarBridgeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.anchor = declaration.declare("cifar10")["calibration"]

    def fixture(self):
        phases = [dict(p, lr=0.001) for p in self.anchor["phases"]]
        row = {"run_id": "synthetic-schema-only", "stage": "validation", "epsilon": "0.05",
               "seed": 7, "lambda_factor": 1.0, "phases": phases,
               "calibration": self.anchor}
        return {"schema": SCHEMA, "protocol_id": "a" * 64, "run": row,
                "row_sha256": protocol.digest(row), "replicate_seed": 7,
                "data_manifest_sha256": "b" * 64, "phases": phases,
                "optimizer": OPTIMIZER, "training_records": 45000,
                "evaluation_split": "selection", "evaluation_records": 5000,
                "optimizer_steps": 2840,
                "epsilon_upper": self.anchor["certificate"]["epsilon_upper_float_rounded_up"],
                "delta": 1e-5, "accuracy_percent": 91.0}

    def test_normalized_summary_is_explicitly_schema_checked(self):
        out = normalize(self.fixture())
        self.assertEqual(out["dataset"], "CIFAR-10")
        self.assertEqual(out["split"], "validation")
        self.assertIn("not independently verified", out["import_scope"])

    def test_tampered_privacy_bound_is_rejected(self):
        raw = self.fixture()
        raw["epsilon_upper"] = 0.0001
        with self.assertRaises(ValueError):
            normalize(raw)


if __name__ == "__main__":
    unittest.main()
