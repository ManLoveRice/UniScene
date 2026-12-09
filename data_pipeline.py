"""Strict LOCO splits, balanced batches and content-addressed frozen FP32 features."""
from pathlib import Path
import hashlib
import json
import math
import os
import tempfile
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from utils.dataset import get_data_transforms, aggregate_features

CATEGORIES = ('breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(obj, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def segmentation_map_path(seg_root, category, split, kind, image_name):
    root = Path(seg_root) / category / split / kind
    candidates = [root / image_name, root / (Path(image_name).stem + '.png')]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(candidates[0])


def inventory(data_root, seg_root, components):
    records = []
    for category in CATEGORIES:
        for split in ('train', 'validation', 'test'):
            root = Path(data_root) / category / split
            if not root.is_dir():
                raise FileNotFoundError(root)
            kinds = sorted(p.name for p in root.iterdir() if p.is_dir())
            expected = {'good'} if split != 'test' else {'good', 'logical_anomalies', 'structural_anomalies'}
            if set(kinds) != expected:
                raise ValueError(f'{category}/{split}: expected {expected}, found {kinds}')
            for kind in kinds:
                images = sorted(p for p in (root / kind).iterdir() if p.suffix.lower() in {'.png', '.jpg', '.bmp'})
                if not images:
                    raise ValueError(f'Empty split: {root / kind}')
                for image in images:
                    seg = segmentation_map_path(seg_root, category, split, kind, image.name)
                    with Image.open(seg) as im:
                        values = np.asarray(im)
                        if values.ndim != 2 or values.size == 0 or values.min() < 0 or values.max() >= components[category]:
                            raise ValueError(f'Invalid component map: {seg}')
                    masks = []
                    if kind != 'good':
                        masks = sorted((Path(data_root) / category / 'ground_truth' / kind / image.stem).glob('*.png'))
                        if not masks:
                            raise FileNotFoundError(f'Missing defect mask for {image}')
                    records.append(dict(category=category, split=split, kind=kind, image=str(image), seg=str(seg),
                        masks=[str(x) for x in masks], image_sha256=digest(image), seg_sha256=digest(seg),
                        mask_sha256=[digest(x) for x in masks]))
    return records


def extractor_signature(config, weight):
    import torchvision
    from PIL import __version__ as pillow_version
    root = Path(__file__).resolve().parent
    # Includes imported feature extraction implementation and backbone code, not unrelated training changes.
    paths = [root / 'utils/dataset.py', root / 'utils/utils.py'] + sorted((root / 'dinov3').rglob('*.py'))
    return dict(encoder=config['encoder'], weight_sha256=digest(weight),
        image_size=config['image_size'], target_layers=config['encoder_target_layers'],
        stride=config['encoder_feat_stride'], dimension=config['encoder_feat_dim'],
        aggregate=config['use_aggregate_features'], padding=False, dtype='float32',
        torch=torch.__version__, torchvision=torchvision.__version__, pillow=pillow_version, numpy=np.__version__, sources={str(p.relative_to(root)): digest(p) for p in paths})


def compatible_extractor_signature(saved, current):
    """Accept legacy manifests whose only extra source hash is the data wrapper."""
    if saved == current:
        return True
    old_sources = saved.get('sources')
    new_sources = current.get('sources')
    if not isinstance(old_sources, dict) or not isinstance(new_sources, dict):
        return False
    # Older prepared caches recorded the experiment-era wrapper filename.
    old_sources = {name: value for name, value in old_sources.items() if name != 'b1_data.py'}
    return ({key: value for key, value in saved.items() if key != 'sources'} ==
            {key: value for key, value in current.items() if key != 'sources'} and
            old_sources == new_sources)


def load_feature(path, expected):
    """Read existing CPU tensor caches or new arrays without converting files on disk."""
    path = Path(path)
    if path.suffix == '.pkl':
        feat = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(feat, torch.Tensor) or tuple(feat.shape) != tuple(expected) or feat.dtype != torch.float32 or not torch.isfinite(feat).all():
            raise ValueError(f'Invalid legacy feature: {path}')
        return feat
    feat = np.load(path, mmap_mode='r', allow_pickle=False)
    if feat.shape != tuple(expected) or feat.dtype != np.float32 or not np.isfinite(feat).all():
        raise ValueError(f'Invalid feature: {path}')
    return torch.from_numpy(np.array(feat, copy=True))


def legacy_cache_root(config):
    """Only reuse the unchanged stage-1 extraction recipe; old cache names omit image size."""
    import yaml
    root = Path(f"{config['data_root']}_cached-{config['encoder']}-{config['encoder_target_layers']}-{config['encoder_feat_stride']}-{config['encoder_feat_dim']}")
    if not root.is_dir():
        return None
    project = Path(__file__).resolve().parent
    baseline = project.parent / '00_logico_reproduce'
    with open(baseline / 'configs/train/mvtec_loco.yaml') as stream:
        original = yaml.safe_load(stream)
    keys = ('image_size', 'encoder', 'encoder_target_layers', 'encoder_feat_stride', 'encoder_feat_dim', 'use_aggregate_features')
    if any(config[k] != original[k] for k in keys):
        raise ValueError('Existing legacy cache extraction settings differ; refusing reuse')
    from utils.utils import get_dinov3_weight_name
    if Path(config['weight']).name != get_dinov3_weight_name(config['encoder']):
        raise ValueError('Legacy cache requires the original pretrained weight identity')
    sources = [Path('utils/dataset.py'), Path('utils/utils.py')]
    sources += [p.relative_to(project) for p in sorted((project / 'dinov3').rglob('*.py'))]
    if any(not (baseline / p).is_file() or digest(project / p) != digest(baseline / p) for p in sources):
        raise ValueError('Feature extraction source differs from stage 1; refusing legacy reuse')
    return root


def prepare_features(records, config, weight, cache_root, device):
    from dinov3.hub.backbones import load_dinov3_model
    signature = extractor_signature(config, weight)
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    root = Path(cache_root) / key
    legacy = legacy_cache_root(config)
    legacy_reused = 0
    data_transform, _ = get_data_transforms(config['image_size'])
    encoder = None
    for index, record in enumerate(records):
        destination = root / (record['image_sha256'] + '.npy')
        expected = (config['encoder_feat_dim'], config['image_size'] // config['encoder_feat_stride'], config['image_size'] // config['encoder_feat_stride'])
        legacy_path = (legacy / record['category'] / record['split'] / record['kind'] / (Path(record['image']).stem + '.pkl')) if legacy is not None else None
        if legacy_path is not None and legacy_path.is_file():
            load_feature(legacy_path, expected)
            record['feature'] = str(legacy_path)
            record['feature_sha256'] = digest(legacy_path)
            legacy_reused += 1
            if (index + 1) % 100 == 0 or index + 1 == len(records):
                print(f'Validated existing features {index + 1}/{len(records)}; encoder calls: 0', flush=True)
            continue
        if legacy is not None:
            raise FileNotFoundError(f'Incomplete legacy cache: {legacy_path}; refusing silent mixed re-extraction')
        root.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            feat = np.load(destination, mmap_mode='r', allow_pickle=False)
            if feat.shape != expected or feat.dtype != np.float32 or not np.isfinite(feat).all():
                raise ValueError(f'Invalid cache: {destination}; do not silently reuse or overwrite')
        else:
            if encoder is None:
                encoder = load_dinov3_model(config['encoder'], pretrained_weight_path=str(weight)).to(device).eval()
                encoder.requires_grad_(False)
            with Image.open(record['image']) as im:
                image = im.convert('RGB').resize((config['image_size'], config['image_size']))
            with torch.no_grad():
                feat = aggregate_features(encoder, config['encoder_target_layers'], config['encoder_feat_stride'],
                    config['encoder_feat_dim'], data_transform, image, device, padding=False).float().cpu().numpy()
            if feat.shape != expected or not np.isfinite(feat).all():
                raise ValueError('Invalid extracted features')
            with tempfile.NamedTemporaryFile(dir=root, prefix='.feature-', delete=False) as stream:
                temporary = Path(stream.name)
                np.save(stream, feat, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        record['feature'] = str(destination)
        record['feature_sha256'] = digest(destination)
        if (index + 1) % 50 == 0:
            print(f'features {index + 1}/{len(records)}', flush=True)
    return dict(signature=signature, records=records, legacy_reused=legacy_reused,
                provenance=('stage1_readonly_cache; original extraction-time weight/image hashes unavailable; current recipe/source checked'
                            if legacy_reused else 'fresh_content_addressed_features'))


class FeatureDataset(Dataset):
    def __init__(self, records, components, config):
        if not records:
            raise ValueError('Empty feature dataset')
        self.records = records
        self.components = components
        self.size = config['image_size']
        self.expected_shape = (config['encoder_feat_dim'], self.size // config['encoder_feat_stride'], self.size // config['encoder_feat_stride'])
        _, self.gt_transform = get_data_transforms(self.size)
        self.category_indices = {c: [i for i, r in enumerate(records) if r['category'] == c] for c in components}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        # No RGB decode/normalization in cached head training or cached evaluation.
        feat = load_feature(record['feature'], self.expected_shape)
        with Image.open(record['seg']) as im:
            seg = np.array(im.resize((self.size, self.size), Image.Resampling.NEAREST), copy=True)
        if seg.ndim != 2 or seg.min() < 0 or seg.max() >= self.components[record['category']]:
            raise ValueError(f'Invalid map IDs: {record["seg"]}')
        out = dict(feat=feat, seg_map=torch.from_numpy(seg.astype(np.int64)),
            category=record['category'], split=record['split'], defect_type=record['kind'],
            image_path=record['image'], label=int(record['kind'] != 'good'), output_size=self.size)
        if record['split'] == 'test':
            gt = torch.zeros(1, self.size, self.size)
            # LOCO images can contain multiple defects: union all component masks for AP/AUC/F1/AUPRO.
            for mask in record['masks']:
                with Image.open(mask) as im:
                    gt = torch.maximum(gt, self.gt_transform(im.convert('L')))
            out['gt'] = gt
        return out


class BalancedBatchSampler(Sampler):
    """Each batch has equal samples per category; shuffle, then cycle smaller classes."""
    def __init__(self, category_indices, batch_size, seed):
        if not category_indices or any(not x for x in category_indices.values()):
            raise ValueError('Every category must have training samples')
        if batch_size <= 0 or batch_size % len(category_indices):
            raise ValueError('batch_size must be a positive multiple of category count')
        if batch_size // len(category_indices) < 2:
            raise ValueError('Need >=2 samples/category to preserve 50% anomaly synthesis')
        self.indices = category_indices
        self.per_category = batch_size // len(category_indices)
        if self.per_category % 2:
            raise ValueError('Use an even per-category batch to preserve 50% synthesis exactly')
        self.seed, self.epoch = seed, 0
        self.steps = math.ceil(max(map(len, category_indices.values())) / self.per_category)

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        streams = {}
        for category, indices in self.indices.items():
            stream = []
            while len(stream) < self.steps * self.per_category:
                stream.extend(rng.permutation(indices).tolist())
            streams[category] = stream
        for step in range(self.steps):
            batch = []
            for stream in streams.values():
                batch.extend(stream[step*self.per_category:(step+1)*self.per_category])
            rng.shuffle(batch)
            yield batch
