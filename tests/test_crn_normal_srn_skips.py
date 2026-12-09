import unittest

import torch
from torch import nn

from models.shared_detector import DINOtxtCRNSRNSMD
from models.unet import UnetModel


class CRNNormalSRNSkipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_srn(self):
        return UnetModel(
            in_channels=4,
            out_channels=4,
            model_channels=32,
            num_res_blocks=2,
            channel_mult=[1, 2, 4],
            attention_mult=[],
        )

    def test_only_decoder_blocks_6_to_8_receive_external_skips(self):
        model = self.make_srn().eval()
        x = torch.randn(1, 4, 64, 64)
        replacements = {
            6: torch.full((1, 32, 64, 64), 6.0),
            7: torch.full((1, 32, 64, 64), 7.0),
            8: torch.full((1, 32, 64, 64), 8.0),
        }
        captured = {}
        handles = []
        def capture(_module, args, index):
            captured[index] = args[0].detach().clone()
        for index, block in enumerate(model.output_blocks):
            # UnetModel executes each Sequential block layer-by-layer, so the
            # block itself has no forward hook call. Hook its first layer to
            # inspect the concatenated decoder input (including the skip).
            handles.append(block[0].register_forward_pre_hook(
                lambda module, args, i=index: capture(module, args, i)))
        try:
            output = model(x, external_skip_features=replacements)
        finally:
            for handle in handles:
                handle.remove()

        self.assertEqual(output.shape, x.shape)
        self.assertEqual(len(model.output_blocks), 9)
        for decoder_index, expected_value in replacements.items():
            injected = captured[decoder_index][:, -replacements[decoder_index].shape[1]:]
            self.assertTrue(torch.equal(injected, replacements[decoder_index]))
            self.assertTrue(torch.all(injected == expected_value))
        # The last three 64x64 skips are the only decoder positions replaced.
        self.assertEqual(set(replacements), {6, 7, 8})
        self.assertEqual(tuple(captured[5].shape[-2:]), (32, 32))

    def test_invalid_index_shape_batch_and_spatial_size_fail(self):
        model = self.make_srn().eval()
        x = torch.randn(1, 4, 64, 64)
        cases = [
            ({9: torch.zeros(1, 32, 64, 64)}, 'out of range'),
            ({8: torch.zeros(2, 32, 64, 64)}, 'batch size'),
            ({8: torch.zeros(1, 31, 64, 64)}, 'expected shape'),
            ({8: torch.zeros(1, 32, 32, 32)}, 'expected shape'),
        ]
        for external, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                model(x, external_skip_features=external)

    def test_regular_srn_forward_accepts_empty_external_mapping(self):
        model = self.make_srn().eval()
        x = torch.randn(1, 4, 64, 64)
        self.assertEqual(model(x).shape, x.shape)
        self.assertEqual(model(x, external_skip_features={}).shape, x.shape)

    def test_branch_uses_detached_normal_crn_features_from_one_paired_forward(self):
        class RecordingCRN(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x, return_features=False, feature_indices=None):
                self.calls += 1
                self.input = x.detach().clone()
                base = x.mean(1, keepdim=True).expand(-1, 4, -1, -1)
                features = [base.requires_grad_() for _ in range(3)]
                return x, features

        class RecordingSRN(nn.Module):
            def forward(self, x, training=False, external_skip_features=None):
                self.input = x
                self.external_skip_features = external_skip_features
                return x

        embeddings = torch.randn(5, 4, 1024)
        model = DINOtxtCRNSRNSMD(
            embeddings,
            feature_dim=512,
            smd_size=8,
            crn_num_res_blocks=2,
            crn_channel=32,
            crn_channel_mult=(1, 2, 4),
            crn_attention_mult=(),
            srn_num_res_blocks=2,
            srn_channel=32,
            srn_channel_mult=(1, 2, 4),
            srn_attention_mult=(),
        )
        recording_crn = RecordingCRN()
        recording_srn = RecordingSRN()
        model.CRN = recording_crn
        model.SRN = recording_srn
        model.scene.smd = nn.Identity()
        feat = torch.randn(1, 512, 64, 64)
        normal_map = torch.zeros(1, 8, 8, dtype=torch.long)
        synthetic_map = torch.ones(1, 8, 8, dtype=torch.long)

        _, crn_reconstruction, _, _ = model.branches(
            feat, normal_map, categories=['breakfast_box'],
            anomaly_seg_map=synthetic_map,
        )

        self.assertEqual(recording_crn.calls, 1)
        self.assertEqual(recording_crn.input.shape[0], 2)
        self.assertTrue(torch.equal(crn_reconstruction, recording_crn.input[1:]))
        self.assertEqual(set(recording_srn.external_skip_features), {6, 7, 8})
        for feature in recording_srn.external_skip_features.values():
            self.assertEqual(feature.shape, (1, 4, 64, 64))
            self.assertFalse(feature.requires_grad)


if __name__ == '__main__':
    unittest.main(verbosity=2)
