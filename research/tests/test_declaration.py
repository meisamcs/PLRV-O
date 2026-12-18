"""Data-free checks for the dashboard's single task-and-budget entry point."""
import hashlib
import json
import unittest
from pathlib import Path

from research.engine.declaration import catalog, declare
from research.server import move, summary


class TaskDeclarationChecks(unittest.TestCase):
    def test_catalog_and_shared_source_are_pinned(self):
        self.assertEqual(set(catalog()["tasks"]), {"mnist", "cifar10", "sst2"})
        root = Path(__file__).resolve().parent.parent
        accountant = root / "engine/finite_accounting.py"
        self.assertEqual(catalog()["accountant_sha256"],
                         hashlib.sha256(accountant.read_bytes()).hexdigest())
        source = json.loads((root / "mnist/source_template.json").read_text())["source_config"]
        self.assertEqual([p["B"] for p in source["phases"]], [1600, 512, 1600])

    def test_cifar_three_phase_declaration_and_transfer(self):
        result = declare("cifar10", "0.05", "0.00001")
        self.assertEqual(result["accountant_sha256"], catalog()["accountant_sha256"])
        self.assertEqual(result["evidence"], "calibration_only_no_training_run")
        self.assertEqual([p["B"] for p in result["phases"]], [1600, 512, 1600])
        self.assertAlmostEqual(result["certificate"]["epsilon_upper_float_rounded_up"],
                               0.04999968884999635, places=12)
        shown = summary(result)
        transferred = move({"anchor_id": shown["anchor_id"], "epsilon": "0.2",
                            "optimizer": "sgd", "anchor_lr": "0.0005"})
        self.assertEqual(transferred["status"], "calibrated")
        self.assertTrue(transferred["certificate"]["verified"])
        self.assertGreater(transferred["phases"][0]["B"], 1600)
        self.assertAlmostEqual(transferred["phases"][0]["lr_candidates"][3]["lr"],
                               0.0005 * transferred["phases"][0]["B"] / 1600)

    def test_sst2_uses_the_same_accountant_for_three_arms(self):
        result = declare("sst2")
        self.assertEqual(result["accountant_sha256"], catalog()["accountant_sha256"])
        self.assertEqual({x["mechanism"] for x in result["arms"]},
                         {"plrvo_sgn", "lap2_sgn", "gaussian_std"})
        self.assertTrue(result["certificate"]["verified"])

    def test_declaration_rejects_unsupported_task_and_archived_geometry_override(self):
        with self.assertRaises(ValueError):
            declare("unknown")
        with self.assertRaises(ValueError):
            declare("cifar10", batch=1024)


if __name__ == "__main__":
    unittest.main()
