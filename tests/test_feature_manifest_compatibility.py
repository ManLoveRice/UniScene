import unittest

from data_pipeline import compatible_extractor_signature


class FeatureManifestCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            'encoder': 'dinov3_vitl16',
            'weight_sha256': 'visual-weight',
            'image_size': 512,
            'target_layers': [23],
            'stride': 8,
            'dimension': 512,
            'aggregate': True,
            'padding': False,
            'dtype': 'float32',
            'torch': '2.11.0',
            'torchvision': '0.26.0',
            'pillow': '12.3.0',
            'numpy': '2.2.6',
            'sources': {'utils/dataset.py': 'dataset', 'dinov3/hub/backbones.py': 'backbone'},
        }

    def test_allows_only_legacy_data_wrapper_hash_difference(self):
        saved = dict(self.base, sources=dict(self.base['sources'], **{'b1_data.py': 'training-wrapper'}))
        self.assertTrue(compatible_extractor_signature(saved, self.base))

    def test_rejects_extraction_source_change(self):
        changed = dict(self.base, sources=dict(self.base['sources'], **{'dinov3/hub/backbones.py': 'changed'}))
        self.assertFalse(compatible_extractor_signature(self.base, changed))

    def test_rejects_encoder_or_weight_change(self):
        changed = dict(self.base, weight_sha256='other-weight')
        self.assertFalse(compatible_extractor_signature(self.base, changed))


if __name__ == '__main__':
    unittest.main(verbosity=2)
