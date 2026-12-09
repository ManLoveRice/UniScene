import sys
from pathlib import Path
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.shared_detector import DINOtxtCRNSRNSMD
from models.unet import AutoencoderModel
from models.model_utils import AttentionBlock
from utils.component_synthesis import compact_map_with_prompt_ids


class PromptMapTests(unittest.TestCase):
    def test_compact_ids_preserve_original_prompt_lookup(self):
        raw = torch.tensor([[7, 2, 2], [9, 7, 2]], dtype=torch.long)
        compact, table = compact_map_with_prompt_ids(raw)
        self.assertEqual(compact.tolist(), [[0, 1, 1], [2, 0, 1]])
        self.assertEqual(table[:3].tolist(), [7, 2, 9])

    def test_rejects_negative_and_too_many_ids(self):
        with self.assertRaises(ValueError):
            compact_map_with_prompt_ids(torch.tensor([[0, -1]], dtype=torch.long))
        with self.assertRaises(ValueError):
            compact_map_with_prompt_ids(torch.arange(65, dtype=torch.long).reshape(1, 65))

    def test_embedding_scatter_uses_lookup_not_compact_index(self):
        embeddings = torch.zeros(5, 8, 1024)
        embeddings[0, 7].fill_(7)
        embeddings[0, 2].fill_(2)
        model = DINOtxtCRNSRNSMD(embeddings, feature_dim=16, smd_size=8,
            crn_num_res_blocks=1, crn_channel=32, crn_channel_mult=(1, 2), crn_attention_mult=(),
            srn_num_res_blocks=1, srn_channel=32, srn_channel_mult=(1, 2), srn_attention_mult=())
        seg = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long)
        lookup = torch.tensor([[7, 2]], dtype=torch.long)
        out = model.text_map(seg, ['breakfast_box'], lookup, output_size=(2, 2))
        self.assertEqual(out[0, 0].tolist(), [[7, 2], [2, 7]])


class BranchStructureTests(unittest.TestCase):
    def _model(self):
        embeddings = torch.randn(5, 7, 1024)
        return DINOtxtCRNSRNSMD(embeddings, feature_dim=16, smd_size=32,
            crn_num_res_blocks=2, crn_channel=32, crn_channel_mult=(1, 2, 4), crn_attention_mult=(),
            srn_num_res_blocks=2, srn_channel=32, srn_channel_mult=(1, 2, 4), srn_attention_mult=())

    def test_outputs_shapes_gradients_and_branch_isolation(self):
        model = self._model()
        feat = torch.randn(2, 16, 16, 16)
        seg = torch.randint(0, 3, (2, 32, 32), dtype=torch.long)
        categories = ['breakfast_box', 'juice_bottle']
        _, crn, srn, smd = model.branches(feat, seg, categories=categories)
        self.assertEqual(crn.shape, feat.shape)
        self.assertEqual(srn.shape, feat.shape)
        self.assertEqual(smd.shape, (2, 1, 32, 32))
        crn.sum().backward(retain_graph=True)
        self.assertIsNotNone(model.CRN.out[-1].weight.grad)
        self.assertIsNotNone(model.scene.text_projection.weight.grad)
        self.assertIsNone(model.SRN.out[-1].weight.grad)
        model.zero_grad(set_to_none=True)
        srn.sum().backward()
        self.assertIsNotNone(model.SRN.out[-1].weight.grad)
        self.assertIsNone(model.scene.smd_project.weight.grad)
        self.assertIsNone(model.scene.text_projection.weight.grad)
        self.assertIsNone(model.CRN.out[-1].weight.grad)
        model.zero_grad(set_to_none=True)
        smd.sum().backward()
        self.assertIsNotNone(model.scene.smd_project.weight.grad)
        self.assertIsNotNone(model.scene.text_projection.weight.grad)
        self.assertIsNone(model.CRN.out[-1].weight.grad)
        self.assertIsNone(model.SRN.out[-1].weight.grad)

    def test_crn_does_not_return_or_retain_attention_hs_and_srn_has_no_attention(self):
        model = self._model()
        x = torch.randn(1, 16, 16, 16)
        crn = model.CRN(torch.randn(1, 512, 8, 8))
        self.assertEqual(model.scene.text_projection.in_channels, 1024)
        self.assertEqual(model.scene.text_projection.out_channels, 512)
        self.assertEqual(model.CRN.input_blocks[0].in_channels, 512)
        self.assertEqual(model.scene.smd_project.in_channels, 512)
        self.assertEqual(model.scene.smd_project.out_channels, 32)
        self.assertEqual(model.SRN.input_blocks[0].in_channels, 16)
        self.assertIsInstance(crn, torch.Tensor)
        self.assertEqual(crn.shape, (1, 16, 8, 8))
        self.assertFalse(any(isinstance(m, AttentionBlock) for m in model.SRN.modules()))
        self.assertTrue(any(isinstance(m, AttentionBlock) for m in model.CRN.modules()))
        self.assertFalse(any('cross' in name.lower() for name, _ in model.named_modules()))


    def test_legacy_logico_autoencoder_keeps_tuple_contract(self):
        model = AutoencoderModel(in_channels=16, out_channels=16, model_channels=32,
                                 num_res_blocks=1, channel_mult=[1, 2], attention_mult=[])
        result = model(torch.randn(1, 16, 8, 8))
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].shape, (1, 16, 8, 8))
        self.assertIsInstance(result[1], list)

    def test_bad_category_and_bad_prompt_lookup_fail_closed(self):
        model = self._model()
        seg = torch.zeros(1, 4, 4, dtype=torch.long)
        with self.assertRaises(ValueError):
            model(torch.randn(1, 16, 4, 4), seg)
        with self.assertRaises(ValueError):
            model.text_map(torch.empty(0, 4, 4, dtype=torch.long), [], output_size=(2, 2))
        with self.assertRaises(ValueError):
            model.text_map(seg, ['not_a_category'])
        with self.assertRaises(ValueError):
            model.text_map(torch.full_like(seg, 8), ['breakfast_box'], torch.zeros(1, 8, dtype=torch.long))

    def test_logical_forward_uses_equal_weight_calibrated_crn_smd_mean(self):
        model = self._model()
        model.CRN_mean = torch.tensor(1.0)
        model.CRN_std = torch.tensor(2.0)
        model.SRN_mean = torch.tensor(0.0)
        model.SRN_std = torch.tensor(1.0)
        model.SMD_mean = torch.tensor(1.0)
        model.SMD_std = torch.tensor(2.0)

        def fixed_raw_maps(feat, seg_map, categories, prompt_id_map=None):
            shape = (feat.shape[0], 1, 4, 4)
            return (torch.full(shape, 5.0), torch.full(shape, 9.0), torch.full(shape, 6.0))

        model.raw_maps = fixed_raw_maps
        model.gaussian_kernel = nn.Identity()
        feat = torch.zeros(1, 16, 4, 4)
        seg = torch.zeros(1, 4, 4, dtype=torch.long)
        logical, structural = model(feat, seg, output_size=4, categories=['breakfast_box'])
        # CRN z-score=(5-1)/2=2; SMD z-score=(6-1)/2=2.5; mean=2.25.
        # The unequal branch scores make this fail if max() is used instead.
        self.assertTrue(torch.allclose(logical, torch.full_like(logical, 2.25)))
        self.assertTrue(torch.allclose(structural, torch.full_like(structural, 9.0)))


if __name__ == '__main__':
    unittest.main()
