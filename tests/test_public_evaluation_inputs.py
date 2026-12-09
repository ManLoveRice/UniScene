import json
import tempfile
import unittest
from pathlib import Path

from data_pipeline import CATEGORIES
from train import get_evaluation_manifest


class PublicEvaluationInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / 'dataset'
        self.maps = self.root / 'my_maps'
        self.features = self.root / 'my_features'
        self.records = []
        for category in CATEGORIES:
            for split, kinds in (('validation', ('good',)),
                                 ('test', ('good', 'logical_anomalies'))):
                for kind in kinds:
                    image_name = f'{category}_{split}_{kind}.png'
                    image = self.data / category / split / kind / image_name
                    seg = self.maps / category / split / kind / image_name
                    image.parent.mkdir(parents=True, exist_ok=True)
                    seg.parent.mkdir(parents=True, exist_ok=True)
                    image.touch()
                    seg.touch()
                    masks = []
                    if kind != 'good':
                        mask = self.data / category / 'ground_truth' / kind / Path(image_name).stem / '000.png'
                        mask.parent.mkdir(parents=True, exist_ok=True)
                        mask.touch()
                    feature = self.features / category / split / kind / f'{len(self.records)}.npy'
                    feature.parent.mkdir(parents=True, exist_ok=True)
                    feature.touch()
                    self.records.append(dict(category=category, split=split, kind=kind,
                                             image=f'/producer/machine/{image_name}',
                                             feature=f'/producer/cache/{feature.name}'))
        self.manifest = self.features / 'manifest.json'
        self.manifest.write_text(json.dumps({'records': self.records}))
        self.config = dict(data_root=str(self.data), seg_root=str(self.maps),
                           feature_root=str(self.features))

    def tearDown(self):
        self.temp.cleanup()

    def test_accepts_user_paths_and_manifest_without_provenance_hashes(self):
        components = {category: 8 for category in CATEGORIES}
        manifest, signature = get_evaluation_manifest(self.config, components)

        self.assertIsNone(signature)
        self.assertEqual(len(manifest['records']), len(self.records))
        record = manifest['records'][0]
        self.assertTrue(Path(record['image']).is_relative_to(self.data))
        self.assertTrue(Path(record['seg']).is_relative_to(self.maps))
        self.assertTrue(Path(record['feature']).is_relative_to(self.features))

    def test_jpeg_image_accepts_generator_png_map_with_matching_stem(self):
        components = {category: 8 for category in CATEGORIES}
        record = self.records[0]
        old_name = Path(record['image']).name
        old_image = self.data / record['category'] / record['split'] / record['kind'] / old_name
        old_map = self.maps / record['category'] / record['split'] / record['kind'] / old_name
        new_name = Path(old_name).with_suffix('.jpg').name
        old_image.rename(old_image.with_suffix('.jpg'))
        old_map.rename(old_map.with_suffix('.png'))
        record['image'] = f'/producer/machine/{new_name}'
        self.manifest.write_text(json.dumps({'records': self.records}))

        manifest, _ = get_evaluation_manifest(self.config, components)

        accepted = manifest['records'][0]
        self.assertTrue(accepted['image'].endswith('.jpg'))
        self.assertTrue(accepted['seg'].endswith('.png'))

    def test_missing_map_or_mask_fails_at_the_consumed_input(self):
        components = {category: 8 for category in CATEGORIES}
        anomaly = next(r for r in self.records if r['kind'] != 'good')
        missing_map = self.maps / anomaly['category'] / anomaly['split'] / anomaly['kind'] / Path(anomaly['image']).name
        missing_map.unlink()
        with self.assertRaises(FileNotFoundError):
            get_evaluation_manifest(self.config, components)

    def test_missing_category_validation_or_test_samples_fails(self):
        components = {category: 8 for category in CATEGORIES}
        self.manifest.write_text(json.dumps({'records': [
            record for record in self.records
            if not (record['category'] == CATEGORIES[0] and record['split'] == 'test')
        ]}))
        with self.assertRaisesRegex(ValueError, 'no test samples'):
            get_evaluation_manifest(self.config, components)

    def test_evaluation_does_not_require_training_records_or_files(self):
        components = {category: 8 for category in CATEGORIES}
        eval_records = [record for record in self.records if record['split'] != 'train']
        eval_records.append({'split': 'train', 'producer_note': 'training artifacts are not needed'})
        self.manifest.write_text(json.dumps({'records': eval_records}))

        manifest, _ = get_evaluation_manifest(self.config, components)

        self.assertTrue(all(record['split'] in ('validation', 'test') for record in manifest['records']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
