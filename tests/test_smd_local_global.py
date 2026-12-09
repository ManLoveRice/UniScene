import unittest

import torch

from models.shared_detector import DINOtxtCRNSRNSMD
from models.local_global_attention import LocalGlobalSMD, SMDLinearAttention2d


class LocalGlobalSMDTests(unittest.TestCase):
    def test_full_resolution_forward_and_stage_gradients(self):
        model = LocalGlobalSMD(input_channels=32)
        x = torch.randn(1, 32, 256, 256)
        observed = {}
        handles = [getattr(model, name).register_forward_hook(
            lambda module, inputs, output, stage=name: observed.__setitem__(stage, tuple(output.shape))
        ) for name in ('stem', 'enc256', 'down128', 'enc128', 'down64', 'middle', 'dec128', 'dec256')]
        y = model(x)
        for handle in handles:
            handle.remove()
        self.assertEqual(tuple(y.shape), (1, 1, 256, 256))
        self.assertEqual(observed['stem'], (1, 32, 256, 256))
        self.assertEqual(observed['enc256'], (1, 32, 256, 256))
        self.assertEqual(observed['down128'], (1, 64, 128, 128))
        self.assertEqual(observed['enc128'], (1, 64, 128, 128))
        self.assertEqual(observed['down64'], (1, 128, 64, 64))
        self.assertEqual(observed['middle'], (1, 128, 64, 64))
        self.assertEqual(observed['dec128'], (1, 64, 128, 128))
        self.assertEqual(observed['dec256'], (1, 32, 256, 256))
        y.square().mean().backward()
        for stage in ('stem', 'enc256', 'enc128', 'middle', 'dec128', 'dec256', 'final'):
            params = list(getattr(model, stage).parameters())
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                                and p.grad.norm() > 0 for p in params), stage)
        attention = model.middle[1]
        self.assertGreater(attention.qkv.weight.grad.norm().item(), 0)

    def test_attention_shape_gradient_and_bad_input(self):
        attention = SMDLinearAttention2d(32, heads=4)
        x = torch.randn(2, 32, 8, 8, requires_grad=True)
        y = attention(x)
        self.assertEqual(y.shape, x.shape)
        y.mean().backward()
        self.assertGreater(attention.qkv.weight.grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            attention(torch.randn(2, 16, 8, 8))

    def test_invalid_model_inputs_fail_closed(self):
        model = LocalGlobalSMD(input_channels=32)
        for bad in (torch.randn(1, 31, 16, 16), torch.randn(1, 32, 3, 16),
                    torch.randn(32, 16, 16)):
            with self.subTest(shape=tuple(bad.shape)), self.assertRaises(ValueError):
                model(bad)

    def test_existing_smd_input_and_shared_projection_gradient_are_preserved(self):
        embeddings = torch.randn(5, 7, 1024)
        model = DINOtxtCRNSRNSMD(
            embeddings, feature_dim=16, smd_size=32,
            crn_num_res_blocks=2, crn_channel=32, crn_channel_mult=(1, 2, 4), crn_attention_mult=(),
            srn_num_res_blocks=2, srn_channel=32, srn_channel_mult=(1, 2, 4), srn_attention_mult=(),
        )
        seg = torch.randint(0, 3, (1, 32, 32), dtype=torch.long)
        _, _, _, logits = model.branches(
            torch.randn(1, 16, 64, 64), seg, categories=['breakfast_box']
        )
        self.assertEqual(tuple(logits.shape), (1, 1, 32, 32))
        logits.mean().backward()
        self.assertIsNotNone(model.scene.smd_project.weight.grad)
        self.assertIsNotNone(model.scene.text_projection.weight.grad)
        self.assertIsNotNone(model.scene.smd.stem[0].weight.grad)


if __name__ == '__main__':
    unittest.main()
