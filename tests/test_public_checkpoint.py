import tempfile
import unittest
from pathlib import Path
import pickle

import torch
import yaml

from checkpointing import load_model_weights
from train import configuration


class PublicCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = torch.nn.Linear(2, 3)
        self.checkpoint = self.root / "best.pth"

    def tearDown(self):
        self.temp.cleanup()

    def write_checkpoint(self, payload):
        torch.save(payload, self.checkpoint)

    def test_strict_load_restores_weights_and_checkpoint_metadata(self):
        expected = torch.nn.Linear(2, 3)
        self.write_checkpoint({"epoch": 185, "protocol": {"crn_loss_y": 4}, "model": expected.state_dict()})

        state = load_model_weights(self.checkpoint, self.model)

        self.assertEqual(state["epoch"], 185)
        self.assertEqual(state["protocol"]["crn_loss_y"], 4)
        for actual, wanted in zip(self.model.parameters(), expected.parameters()):
            torch.testing.assert_close(actual, wanted)

    def test_missing_checkpoint_fails(self):
        with self.assertRaises(FileNotFoundError):
            load_model_weights(self.checkpoint, self.model)

    def test_corrupt_checkpoint_fails(self):
        self.checkpoint.write_bytes(b"not a torch checkpoint")
        with self.assertRaises((RuntimeError, EOFError, ValueError, pickle.UnpicklingError)):
            load_model_weights(self.checkpoint, self.model)

    def test_checkpoint_without_model_state_fails(self):
        self.write_checkpoint({"epoch": 185})
        with self.assertRaisesRegex(ValueError, "model state dict"):
            load_model_weights(self.checkpoint, self.model)

    def test_missing_or_unexpected_model_key_fails_strictly(self):
        self.write_checkpoint({"model": {"weight": self.model.weight.detach().clone()}})
        with self.assertRaises(RuntimeError):
            load_model_weights(self.checkpoint, self.model)

    def test_shape_mismatch_fails_strictly(self):
        self.write_checkpoint({"model": {"weight": torch.zeros(4, 2), "bias": torch.zeros(4)}})
        with self.assertRaises(RuntimeError):
            load_model_weights(self.checkpoint, self.model)

    def test_configuration_rejects_crn_loss_y_other_than_four(self):
        config_path = self.root / "invalid.yaml"
        config = yaml.safe_load((Path(__file__).parents[1] / "configs/default.yaml").read_text())
        config["crn_loss_y"] = 2
        config_path.write_text(yaml.safe_dump(config))

        with self.assertRaisesRegex(ValueError, "crn_loss_y must be exactly 4"):
            configuration(config_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
