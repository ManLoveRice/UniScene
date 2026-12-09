"""Explicit prepare/train/evaluate entry points. No default training action."""
import argparse
import copy
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml
from data_pipeline import (CATEGORIES, BalancedBatchSampler, FeatureDataset, atomic_json,
                     digest, inventory, prepare_features, extractor_signature,
                     compatible_extractor_signature, segmentation_map_path)
from checkpointing import (run_lock, rng_state, restore_rng, SyncCheckpointWriter,
                           load_latest, load_model_weights, compatible_protocol)
from evaluation_metrics import cheap_proxy, task_metrics, image_scores, PROXY_METRICS, TASKS
from models.shared_detector import DINOtxtCRNSRNSMD
from dinotxt_text import load_embeddings, save_embeddings
from utils.losses import global_cosine_hm_adaptive
from utils.component_synthesis import ComponentSynthesizer
from utils.utils import setup_seed, WarmCosineScheduler

ROOT = Path(__file__).resolve().parent
PROJECT = 'logico-shared-scene'
CRN_LOSS_Y = 4
GRAD_CLIP_MAX_NORM = {'scene': 1.0, 'CRN': 2.0, 'SRN': 2.0, 'SMD': 2.0}


def configuration(path):
    with open(path) as stream:
        config = yaml.safe_load(stream)
    if config.get('encoder') != 'dinov3_vitl16':
        raise ValueError('This model requires isolated DINOv3-L/16 visual features')
    if (config.get('image_size') != 512 or config.get('encoder_feat_stride') != 8
            or config.get('encoder_feat_dim') != 512 or config.get('encoder_target_layers') != [23]):
        raise ValueError('Expected 512 input, final-block layer-23 L/16 feature aggregation, 512 channels, stride 8')
    if config.get('crn_loss_y') != CRN_LOSS_Y:
        raise ValueError(f'crn_loss_y must be exactly {CRN_LOSS_Y}')
    for key in ('data_root', 'seg_root', 'feature_root', 'run_root', 'weight', 'text_weight', 'text_embedding_path'):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f'{key} must be a non-empty external path')
    for key in ('total_epochs', 'batch_size', 'evaluation_frep', 'warmup_steps', 'num_workers'):
        if not isinstance(config[key], int) or isinstance(config[key], bool):
            raise ValueError(f'{key} must be an integer')
    if config['total_epochs'] <= 0 or config['evaluation_frep'] <= 0 or config['num_workers'] < 0 or config['warmup_steps'] < 0:
        raise ValueError('Invalid epoch/worker/warmup configuration')
    if config['batch_size'] <= 0 or config['batch_size'] % 10:
        raise ValueError('batch_size must be a positive multiple of 10 (five equal even groups)')
    if not 0 < config['final_learning_rate'] <= config['learning_rate'] or config['weight_decay'] < 0:
        raise ValueError('Invalid learning-rate/weight-decay configuration')
    smd_weight = config.get('smd_loss_weight', 1.0)
    if (not isinstance(smd_weight, (int, float)) or isinstance(smd_weight, bool)
            or not math.isfinite(smd_weight) or smd_weight < 0):
        raise ValueError('smd_loss_weight must be a non-negative number')
    if config['feature_dtype'] != 'float32' or not config['use_aggregate_features']:
        raise ValueError('This model configuration preserves FP32 aggregate features')
    if config['compute_spro']:
        raise ValueError('Training must not compute sPRO; use evaluate --formal')
    if not 0 <= config['max_ratio'] <= 1:
        raise ValueError('Invalid max_ratio')
    for destination_value in (config['feature_root'], config['run_root']):
        destination = Path(destination_value).resolve()
        if ROOT == destination or ROOT in destination.parents:
            raise ValueError('Large generated artifacts must stay outside code project')
        for read_only in ('data_root', 'seg_root'):
            readonly = Path(config[read_only]).resolve()
            if readonly == destination or readonly in destination.parents:
                raise ValueError('Do not write artifacts inside dataset/maps')
    roots=[Path(config[k]).resolve() for k in ('feature_root','run_root')]
    for i,a in enumerate(roots):
        for b in roots[i+1:]:
            if a==b or a in b.parents or b in a.parents:
                raise ValueError('Feature and checkpoint roots must be disjoint')
    components, prompts = {}, {}
    for category in CATEGORIES:
        path = ROOT / 'configs/segmentations/mvtec_loco' / f'{category}.yaml'
        with open(path) as stream:
            prompts[category] = yaml.safe_load(stream)
        components[category] = len(prompts[category]['prompts'])
    return config, components, prompts


def make_synthesizer(config):
    return ComponentSynthesizer(smd_size=config['mask_size'], seed=config['seed'],
                         **config['synthesizer'])


def build_model(config, device, strict_resources=True):
    embeddings = load_embeddings(config['text_embedding_path'], config['text_weight'],
                                 strict=strict_resources)
    model_config = config['model']
    model = DINOtxtCRNSRNSMD(
        embeddings, feature_dim=config['encoder_feat_dim'], smd_size=config['mask_size'],
        crn_num_res_blocks=model_config['CRN_num_res_blocks'],
        crn_channel=model_config['CRN_channel'],
        crn_channel_mult=model_config['CRN_channel_mult'],
        crn_attention_mult=model_config['CRN_attention_mult'],
        srn_num_res_blocks=model_config['SRN_num_res_blocks'],
        srn_channel=model_config['SRN_channel'],
        srn_channel_mult=model_config['SRN_channel_mult'],
        srn_attention_mult=model_config['SRN_attention_mult']).to(device)
    return model


def make_loader(records, components, config, split, training=False):
    dataset = FeatureDataset(records, components, config)
    workers = config['num_workers'] if training else 0
    kwargs = dict(num_workers=workers, pin_memory=torch.cuda.is_available(),
                  generator=torch.Generator().manual_seed(config['seed']))
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    if training:
        sampler = BalancedBatchSampler(dataset.category_indices, config['batch_size'], config['seed'])
        return DataLoader(dataset, batch_sampler=sampler, **kwargs)
    return DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, **kwargs)


def loaders_for(records, components, config, split):
    return {category: make_loader([r for r in records if r['category'] == category and r['split'] == split],
        components, config, split) for category in CATEGORIES}


def synthesize(data, synthesizer):
    selected=[]
    for category in CATEGORIES:
        indices = [i for i, c in enumerate(data['category']) if c == category]
        selected.extend(indices[:int(len(indices)*synthesizer.ano_percent)])
    data.update(synthesizer(data['feat'],data['seg_map'],data['image_path'],selected=sorted(selected)))
    return data


def synchronize(device):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device=device)



def losses_for(model, data, return_smd_components=False, smd_loss_weight=1.0):
    feats, reconstruction, structural, smd_logits = model.branches(
        data['feat'], data['seg_map'], data['anomaly_seg_map'], training=True,
        categories=data['category'], prompt_id_map=data.get('prompt_id_map'))
    categories = data['category']
    if len(categories) != feats.shape[0] or not categories or set(categories) - set(CATEGORIES):
        raise ValueError('Invalid loss-group categories')
    crn, srn, smd_focal, smd_l1 = [], [], [], []
    for category in CATEGORIES:
        indices = [i for i, name in enumerate(categories) if name == category]
        if not indices:
            continue
        # CRN reconstructs the original, unfiltered normal DINOv3 visual target.
        crn.append(global_cosine_hm_adaptive(feats[indices], reconstruction[indices], y=CRN_LOSS_Y))
        srn.append(global_cosine_hm_adaptive(feats[indices], structural[indices], y=4))
        target = F.interpolate(data['masks'][indices, None].to(model.device),
                               size=(model.scene.size, model.scene.size), mode='nearest')[:, 0]
        logits = F.interpolate(smd_logits[indices], size=target.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        from torchvision.ops.focal_loss import sigmoid_focal_loss
        smd_focal.append(sigmoid_focal_loss(logits, target).mean())
        smd_l1.append(F.l1_loss(logits.sigmoid(), target))
    crn_loss, srn_loss = (torch.stack(x).mean() for x in (crn, srn))
    smd_focal_loss = torch.stack(smd_focal).mean()
    smd_l1_loss = torch.stack(smd_l1).mean()
    smd_base_loss = 5 * smd_focal_loss + smd_l1_loss
    smd_loss = smd_loss_weight * smd_base_loss
    if return_smd_components:
        return (crn_loss, srn_loss, smd_loss), dict(
            focal=smd_focal_loss,
            focal_weighted=5 * smd_focal_loss,
            l1=smd_l1_loss,
            base_total=smd_base_loss,
            weight=smd_loss_weight,
            total=smd_loss,
        )
    return crn_loss, srn_loss, smd_loss


@torch.no_grad()
def calibrate(model, loaders):
    if set(loaders) != set(CATEGORIES):
        raise ValueError('Calibration requires all five categories')
    arrays, counts = [[], [], []], {}
    for category, loader in loaders.items():
        counts[category] = 0
        for data in loader:
            if any(x != 'validation' for x in data['split']) or bool(data['label'].any()):
                raise ValueError('Calibration must use normal validation only')
            if any(x != category for x in data['category']):
                raise ValueError('Calibration category mismatch')
            counts[category] += len(data['category'])
            for values, raw in zip(arrays, model.raw_maps(data['feat'], data['seg_map'], [category]*len(data['category']))):
                # Normalize branch statistics at the common evaluation resolution.
                raw = F.interpolate(raw, size=model.scene.size, mode='bilinear', align_corners=True)
                values.append(raw.flatten().cpu())
        if counts[category] == 0:
            raise ValueError('Empty validation category')
    stats = {}
    for branch, values in zip(('CRN','SRN','SMD'), arrays):
        flat = torch.cat(values)
        if not torch.isfinite(flat).all():
            raise ValueError('Nonfinite calibration')
        k = int(flat.numel()*.2)
        if k < 2:
            raise ValueError('Insufficient calibration pixels')
        selected = flat.topk(k, sorted=False).values
        mean, std = selected.mean(), selected.std()
        if not torch.isfinite(std) or std <= 0:
            raise ValueError('Degenerate calibration')
        setattr(model, branch+'_mean', mean.to(model.device))
        setattr(model, branch+'_std', std.to(model.device))
        stats[branch] = dict(mean=mean.item(), std=std.item(), pixels=flat.numel(), selected_pixels=k)
    return dict(source='validation/good', scope='five_categories_pooled', images=counts, top_fraction=.2, branches=stats)


@torch.no_grad()
def evaluate(model, validation, test, config, formal=False):
    model.eval()
    started = time.perf_counter()
    calibration = calibrate(model, validation)
    calibration_seconds = time.perf_counter() - started
    if formal:
        print('FORMAL_CALIBRATION_COMPLETED: pooled normal validation', flush=True)
    results, timing = {}, {}
    for category, loader in test.items():
        image_pred, pixel_pred, labels, masks, paths, kinds = [], [], [], [], [], []
        synchronize(model.device)
        start = time.perf_counter()
        for data in loader:
            predictions = model(data['feat'], data['seg_map'], output_size=data['output_size'][0].item(), categories=data['category'])
            predictions = [F.interpolate(p, size=config['resize_mask'], mode='bilinear', align_corners=False) for p in predictions]
            mask = F.interpolate((data['gt'] > 0.5).float(), size=config['resize_mask'], mode='nearest')
            if any(not torch.isfinite(p).all() for p in predictions):
                raise ValueError('Nonfinite test prediction')
            image_pred.append(torch.stack([image_scores(p, config['max_ratio']).cpu() for p in predictions], 1))
            pixel_pred.append(torch.stack([p.cpu() for p in predictions], 1))
            labels.extend(data['label'].tolist())
            masks.append(mask)
            paths.extend(data['image_path'])
            kinds.extend(data['defect_type'])
        synchronize(model.device)
        inference_seconds = time.perf_counter() - start
        image_pred = torch.cat(image_pred).numpy()
        pixel_pred = torch.cat(pixel_pred).squeeze(2).numpy()
        masks = torch.cat(masks).squeeze(1).numpy().astype(np.uint8)
        metric_start = time.perf_counter()
        per_head = [task_metrics(image_pred[:,h], pixel_pred[:,h], labels, masks, kinds, full=formal) for h in range(2)]
        results[category] = {task: per_head[h][task] for h,task in enumerate(TASKS)}
        results[category].update({'Log-iAUC': per_head[0]['Log-iAUC'], 'Str-iAUC': per_head[1]['Str-iAUC']})
        results[category]['mean-iAUC'] = (results[category]['Log-iAUC']+results[category]['Str-iAUC'])/2
        if formal:
            from utils.metrics import compute_pixelwise_sPRO_metrics
            print(f'FORMAL_SPRO_STARTED: {category}', flush=True)
            # Each branch is a separate [N,H,W] map array. Preserve the
            # registered fixed tasks: logical=mean(CRN,SMD), structural=SRN.
            spro = [compute_pixelwise_sPRO_metrics(
                pixel_pred[:, h], paths, str(Path(config['data_root']) / category))
                    for h in range(2)]
            logical, structural = spro[0]['Log-sPRO'], spro[1]['Str-sPRO']
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (logical, structural)):
                raise ValueError(f'Invalid sPRO values for {category}')
            results[category].update({'Log-sPRO': logical, 'Str-sPRO': structural,
                                     'mean-sPRO': (logical + structural) / 2})
            print(f'FORMAL_SPRO_COMPLETED: {category} Log={logical:.6f} Str={structural:.6f}', flush=True)
        timing[category] = dict(test_images=len(paths), cached_inference_and_io_seconds=inference_seconds,
                                metric_seconds=time.perf_counter() - metric_start)
    # Unweighted five-category macro; do not let category test counts change the protocol.
    macro = {task: {metric: float(np.mean([results[c][task][metric] for c in CATEGORIES]))
                    for metric in results[CATEGORIES[0]][task]} for task in TASKS}
    for metric in ('Log-iAUC', 'Str-iAUC', 'mean-iAUC') + (('Log-sPRO', 'Str-sPRO', 'mean-sPRO') if formal else ()):
        macro[metric] = float(np.mean([results[c][metric] for c in CATEGORIES]))
    return dict(categories=results, macro=macro, cheap_proxy=cheap_proxy(results), calibration=calibration,
                calibration_seconds=calibration_seconds, timing=timing, spro_complete=formal,
                status='formal_evaluation' if formal else 'exploratory_without_spro',
                selection='test_selected_checkpoint; report alongside fixed-final latest')


@torch.no_grad()
def evaluate_spro_only(model, validation, test, config, checkpoint_path):
    """Evaluate only the selected best checkpoint's LOCO sPRO metrics."""
    from utils.metrics import compute_pixelwise_sPRO_metrics

    model.eval()
    started = time.perf_counter()
    calibration = calibrate(model, validation)
    calibration_seconds = time.perf_counter() - started
    results, timing = {}, {}
    for category, loader in test.items():
        pixel_predictions, paths = [], []
        synchronize(model.device)
        inference_started = time.perf_counter()
        for data in loader:
            predictions = model(data['feat'], data['seg_map'], output_size=data['output_size'][0].item(), categories=data['category'])
            predictions = [F.interpolate(p, size=config['resize_mask'], mode='bilinear', align_corners=False)
                           for p in predictions]
            if any(not torch.isfinite(p).all() for p in predictions):
                raise ValueError(f'Nonfinite best-checkpoint prediction for {category}')
            pixel_predictions.append(torch.stack(predictions, dim=1).cpu())
            paths.extend(data['image_path'])
        synchronize(model.device)
        inference_seconds = time.perf_counter() - inference_started
        # Keep each task as an independent [N,H,W] array.  The sPRO reader
        # resizes one map at a time with OpenCV and rejects a task dimension.
        pixel_predictions = torch.cat(pixel_predictions).squeeze(2).numpy()
        metric_started = time.perf_counter()
        task_metrics = [compute_pixelwise_sPRO_metrics(
            pixel_predictions[:, task], paths, str(Path(config['data_root']) / category))
                        for task in range(pixel_predictions.shape[1])]
        metrics = {
            'Log-sPRO': task_metrics[0]['Log-sPRO'],
            'Str-sPRO': task_metrics[1]['Str-sPRO'],
            'mean-sPRO': (task_metrics[0]['Log-sPRO'] + task_metrics[1]['Str-sPRO']) / 2,
        }
        if set(metrics) != {'Log-sPRO', 'Str-sPRO', 'mean-sPRO'} or any(
                not np.isfinite(value) or not 0 <= value <= 1 for value in metrics.values()):
            raise ValueError(f'Invalid best-checkpoint sPRO metrics for {category}: {metrics}')
        results[category] = metrics
        timing[category] = dict(test_images=len(paths), inference_seconds=inference_seconds,
                                spro_seconds=time.perf_counter() - metric_started)
    macro = {metric: float(np.mean([results[category][metric] for category in CATEGORIES]))
             for metric in ('Log-sPRO', 'Str-sPRO', 'mean-sPRO')}
    checkpoint_path = Path(checkpoint_path)
    report = dict(checkpoint='best', epoch=None, checkpoint_sha256=digest(checkpoint_path),
                  calibration=calibration, calibration_seconds=calibration_seconds,
                  categories=results, macro=macro, timing=timing,
                  metrics='sPRO only; max FPR 0.05; no P-AUC/AUPRO; no checkpoint reselection')
    return report


def code_version():
    paths = sorted(p for p in ROOT.rglob('*') if (p.suffix in ('.py', '.yaml', '.sh') or p == ROOT / 'baseline.json') and 'tests' not in p.parts)
    return hashlib.sha256(''.join(str(p.relative_to(ROOT)) + digest(p) for p in paths).encode()).hexdigest()


def _grad_norm(parameters):
    values = [p.grad.detach().norm(2).item() for p in parameters if p.grad is not None]
    return math.sqrt(sum(value * value for value in values)) if values else 0.0


def get_manifest(config, components):
    path = Path(config['feature_root']) / 'manifest.json'
    with open(path) as stream:
        manifest = json.load(stream)
    if not compatible_extractor_signature(manifest['signature'], extractor_signature(config, config['weight'])):
        raise ValueError('Feature encoder/config/source mismatch: run prepare for this version')
    current = inventory(config['data_root'], config['seg_root'], components)
    saved = [{k: v for k, v in r.items() if k not in ('feature', 'feature_sha256')} for r in manifest['records']]
    if current != saved:
        raise ValueError('Dataset, masks or maps changed since feature preparation')
    for record in manifest['records']:
        if not Path(record['feature']).is_file():
            raise FileNotFoundError(record['feature'])
        if digest(record['feature']) != record['feature_sha256']:
            raise ValueError(f'Feature checksum mismatch: {record["feature"]}')
    return manifest, digest(path)


def _public_feature_path(value, feature_root, category, split, kind, image):
    """Resolve a feature path without relying on the producer machine's paths."""
    value = Path(value)
    feature_root = Path(feature_root)
    candidates = []
    if value.is_absolute():
        candidates.append(value)
    else:
        candidates.append(feature_root / value)
    candidates.extend((
        feature_root / category / split / kind / value.name,
        feature_root / value.name,
    ))
    candidates.extend(feature_root.rglob(value.name))
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f'Feature file for {category}/{split}/{kind}/{image} was not found under {feature_root}: {value}'
    )


def get_evaluation_manifest(config, components):
    """Load the feature-to-sample mapping for public evaluation.

    A published evaluator must be portable across machines and user-generated
    maps/caches.  The manifest is therefore treated as a mapping only: no
    producer source hash, dataset inventory, image hash, map hash, or feature
    checksum is compared here.  Feature shape/dtype/finite-value checks remain
    in FeatureDataset.load_feature when a sample is read. Training records are
    ignored because evaluation never consumes them.
    """
    path = Path(config['feature_root']) / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing feature manifest: {path}. Run the feature preparation script or provide an equivalent manifest.'
        )
    with open(path) as stream:
        manifest = json.load(stream)
    records = manifest.get('records') if isinstance(manifest, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError(f'Feature manifest must contain a non-empty records list: {path}')

    remapped = []
    required = ('category', 'split', 'kind', 'image', 'feature')
    expected_kinds = {
        'train': {'good'},
        'validation': {'good'},
        'test': {'good', 'logical_anomalies', 'structural_anomalies'},
    }
    for record in records:
        if isinstance(record, dict) and record.get('split') == 'train':
            continue
        if not isinstance(record, dict) or any(key not in record for key in required):
            raise ValueError(f'Invalid evaluation manifest record in {path}')
        category, split, kind = record['category'], record['split'], record['kind']
        if category not in CATEGORIES or split not in expected_kinds or kind not in expected_kinds[split]:
            raise ValueError(f'Invalid evaluation manifest sample: {category}/{split}/{kind}')
        image = Path(record['image']).name
        image_path = Path(config['data_root']) / category / split / kind / image
        seg_path = segmentation_map_path(config['seg_root'], category, split, kind, image)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if not seg_path.is_file():
            raise FileNotFoundError(seg_path)
        masks = []
        if kind != 'good':
            masks = sorted((Path(config['data_root']) / category / 'ground_truth' / kind /
                            Path(image).stem).glob('*.png'))
            if not masks:
                raise FileNotFoundError(f'Missing defect mask for {image_path}')
        feature = _public_feature_path(record['feature'], config['feature_root'],
                                       category, split, kind, image)
        remapped.append(dict(category=category, split=split, kind=kind,
                             image=str(image_path), seg=str(seg_path),
                             masks=[str(mask) for mask in masks], feature=str(feature)))

    counts = Counter((record['category'], record['split']) for record in remapped)
    for category in CATEGORIES:
        for split in ('validation', 'test'):
            if counts[(category, split)] == 0:
                raise ValueError(f'Feature manifest has no {split} samples for {category}')
    return dict(signature=manifest.get('signature'), records=remapped), None


def train(config, components, prompts, records, protocol, device, resume):
    directory = Path(config['run_root'])
    synthesizer=make_synthesizer(config)
    with run_lock(directory):
        if not resume and any((directory / x).exists() for x in ('latest.pth', 'best.pth', 'protocol.json', 'status.json')):
            raise FileExistsError('Run already exists; resume explicitly or choose a new run root')
        if resume and not (directory / 'latest.pth').is_file():
            raise FileNotFoundError('Cannot resume without latest.pth')
        if not resume:
            atomic_json(directory / 'protocol.json', protocol)
        model = build_model(config, device)
        if not resume:
            try:
                bilateral_estimation = dict(enabled=False, reason='CRN target is the original unfiltered visual feature map')
                atomic_json(directory / 'bilateral_estimation.json', bilateral_estimation)
            except BaseException as exc:
                atomic_json(directory / 'status.json', dict(status='FAILED', stage='bilateral_estimation', error=repr(exc)))
                raise
        optimizer = torch.optim.AdamW(model.get_trainable_params(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        training = make_loader([r for r in records if r['split'] == 'train'], components, config, 'train', training=True)
        total_steps = config['total_epochs'] * len(training)
        if config['warmup_steps'] >= total_steps:
            raise ValueError('Warmup must be shorter than the total training steps')
        scheduler = WarmCosineScheduler(optimizer, config['learning_rate'], config['final_learning_rate'], total_steps, config['warmup_steps'])
        validation, testing = loaders_for(records, components, config, 'validation'), loaders_for(records, components, config, 'test')
        begin, best_score, best_epoch = 0, None, None
        if resume:
            state = load_latest(directory, protocol)
            model.load_state_dict(state['model'], strict=True)
            bilateral_estimation = state.get('bilateral_estimation', {'enabled': False})
            model.restore_calibration(state['calibration_state'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            restore_rng(state['rng'])
            synthesizer.load_state_dict(state['synthesis_rng'])
            begin, best_score, best_epoch = state['epoch'], state['best_score'], state['best_epoch']
            del state  # Do not retain the loaded CPU checkpoint alongside the next snapshot.
        if begin > config['total_epochs']:
            raise ValueError('Checkpoint epoch exceeds configured endpoint')
        if begin == config['total_epochs'] and (directory / 'status.json').exists():
            previous = json.loads((directory / 'status.json').read_text())
            if previous['status'] == 'COMPLETED_EXPLORATORY':
                raise ValueError('Run already completed; use evaluate for explicit re-evaluation')
        atomic_json(directory / 'status.json', dict(status='RUNNING', epoch=begin, total_epochs=config['total_epochs']))
        writer = SyncCheckpointWriter(directory)
        writer.last_committed_epoch = begin
        try:
            for epoch in range(begin, config['total_epochs']):
                training.batch_sampler.epoch = epoch
                model.train()
                # Accumulate CRN, SRN, unweighted SMD focal, and SMD L1 separately.
                losses = torch.zeros(4, device=device)
                grad_norm_stats = {name: dict(total=0.0, maximum=0.0, clipped_batches=0)
                                   for name in ('scene', 'CRN', 'SRN', 'SMD')}
                synthesizer.counts.clear()
                if device.startswith('cuda'):
                    torch.cuda.reset_peak_memory_stats()
                synchronize(device)
                start = time.perf_counter()
                for step, data in enumerate(training):
                    writer.check()
                    optimizer.zero_grad(set_to_none=True)
                    training_data = synthesize(data, synthesizer)
                    branch_losses, smd_loss_parts = losses_for(
                        model, training_data, return_smd_components=True,
                        smd_loss_weight=config.get('smd_loss_weight', 1.0))
                    loss = sum(branch_losses)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                    module_parameters = {
                        'scene': [p for name, p in model.scene.named_parameters()
                                  if not name.startswith('smd.')],
                        'CRN': list(model.CRN.parameters()),
                        'SRN': list(model.SRN.parameters()),
                        'SMD': list(model.scene.smd.parameters()),
                    }
                    batch_grad_norms = {}
                    for name, parameters in module_parameters.items():
                        max_norm = GRAD_CLIP_MAX_NORM[name]
                        norm = float(nn.utils.clip_grad_norm_(parameters, max_norm,
                                                             error_if_nonfinite=True))
                        batch_grad_norms[name] = norm
                        stats = grad_norm_stats[name]
                        stats['total'] += norm
                        stats['maximum'] = max(stats['maximum'], norm)
                        stats['clipped_batches'] += int(norm > max_norm)
                    optimizer.step()
                    scheduler.step()
                    losses += torch.stack([
                        branch_losses[0].detach(), branch_losses[1].detach(),
                        smd_loss_parts['focal'].detach(), smd_loss_parts['l1'].detach()])
                    if epoch == begin and step == 0:
                        started = dict(event='FIRST_OPTIMIZER_STEP_COMPLETED', epoch=epoch+1, step=1,
                            utc_time=datetime.now(timezone.utc).isoformat(),
                            branch_loss=[x.detach().item() for x in branch_losses],
                            smd_loss={name: (value.detach().item() if torch.is_tensor(value)
                                             else float(value))
                                      for name, value in smd_loss_parts.items()},
                            shared_grad_norm=batch_grad_norms['scene'],
                            gradient_norms_before_clip=batch_grad_norms,
                            gradient_clip_max_norm=GRAD_CLIP_MAX_NORM,
                            peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None)
                        atomic_json(directory / 'startup.json', started)
                        print(json.dumps(started, allow_nan=False), flush=True)
                synchronize(device)
                train_seconds = time.perf_counter() - start
                gradient_norms = {
                    name: dict(mean=stats['total'] / len(training), max=stats['maximum'],
                               clipped_batches=stats['clipped_batches'],
                               clipped_batch_fraction=stats['clipped_batches'] / len(training),
                               max_norm=GRAD_CLIP_MAX_NORM[name])
                    for name, stats in grad_norm_stats.items()
                }
                report, improved = None, False
                if (epoch + 1) % config['evaluation_frep'] == 0 or epoch + 1 == config['total_epochs']:
                    writer.flush()  # Release snapshot RAM and surface failures before evaluation.
                    report = evaluate(model, validation, testing, config)
                    score = report['cheap_proxy']
                    improved = best_score is None or score > best_score
                    if improved:
                        best_score, best_epoch = score, epoch + 1
                state = dict(epoch=epoch+1, model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    rng=rng_state(), synthesis_rng=synthesizer.state_dict(), best_score=best_score, best_epoch=best_epoch, calibration_state=model.calibration_state(),
                    protocol=protocol, bilateral_estimation=bilateral_estimation, evaluation=report)
                summary = dict(epoch=epoch+1,
                    shared_grad_norm_mean=gradient_norms['scene']['mean'],
                    gradient_norms_before_clip=gradient_norms,
                    branch_loss=[
                        (losses[0] / len(training)).item(),
                        (losses[1] / len(training)).item(),
                        (config.get('smd_loss_weight', 1.0) *
                         (5 * losses[2] / len(training) + losses[3] / len(training))).item()],
                    smd_loss={
                        'focal': (losses[2] / len(training)).item(),
                        'focal_weighted': (5 * losses[2] / len(training)).item(),
                        'l1': (losses[3] / len(training)).item(),
                        'base_total': (5 * losses[2] / len(training) + losses[3] / len(training)).item(),
                        'weight': config.get('smd_loss_weight', 1.0),
                        'total': (config.get('smd_loss_weight', 1.0) *
                                  (5 * losses[2] / len(training) + losses[3] / len(training))).item(),
                    },
                    train_seconds=train_seconds,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
                    lr_next=optimizer.param_groups[0]['lr'], best_epoch=best_epoch, best_score=best_score,
                    steps=len(training), samples=len(training)*config['batch_size'],
                    synthesis=dict(synthesizer.counts), evaluation=report)
                def committed(timing, saved_summary=copy.deepcopy(summary)):
                    # Bind this epoch's metadata before the main loop advances. Only the
                    # main thread owns status.json, so a late save cannot overwrite FAILED.
                    saved_summary.update(timing)
                    atomic_json(directory / 'epochs' / f'{saved_summary["epoch"]:04d}.json', saved_summary)
                    print(json.dumps({k: v for k, v in saved_summary.items() if k != 'evaluation'}, allow_nan=False), flush=True)
                writer.submit(state, improved, on_commit=committed)
                del state
                committed_epoch = writer.last_committed_epoch
                atomic_json(directory / 'status.json', dict(status='RUNNING', epoch=epoch+1,
                    checkpoint_epoch_at_status_write=committed_epoch,
                    pending_checkpoint_epoch=epoch+1 if committed_epoch < epoch+1 else None,
                    resume_source='latest.pth; epoch stored inside checkpoint is authoritative',
                    total_epochs=config['total_epochs']))
            writer.close()  # All files and epoch logs must be committed before final reads.
            # Both saved checkpoints are evaluated explicitly; never reselect using final evaluation.
            for name in ('best', 'latest'):
                state = load_model_weights(directory / f'{name}.pth', model)
                bilateral_estimation = state.get('bilateral_estimation', {'enabled': False})
                report = evaluate(model, validation, testing, config)
                report.update(checkpoint=name, epoch=state['epoch'], checkpoint_sha256=digest(directory/f'{name}.pth'))
                atomic_json(directory / f'{name}_exploratory.json', report)
            from reports import write_report
            write_report(directory)
            atomic_json(directory / 'status.json', dict(status='COMPLETED_EXPLORATORY', epoch=config['total_epochs'], spro_complete=False))
        except BaseException as exc:
            save_error = None
            try:
                writer.close()
            except BaseException as pending_exc:
                save_error = repr(pending_exc)
            atomic_json(directory / 'status.json', dict(status='FAILED', attempted_epoch=(epoch+1 if 'epoch' in locals() else begin),
                checkpoint_epoch_at_status_write=writer.last_committed_epoch,
                resume_source='latest.pth; epoch stored inside checkpoint is authoritative', error=repr(exc), checkpoint_drain_error=save_error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'prepare-text', 'train', 'evaluate'))
    parser.add_argument('--config', default=str(ROOT / 'configs/default.yaml'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--formal', action='store_true', help='Final-only sPRO, P-AUC and AUPRO, both checkpoints')
    parser.add_argument('--best-only', action='store_true',
                        help='Evaluate only best.pth; do not require or evaluate latest.pth')
    parser.add_argument('--best-spro-only', action='store_true',
                        help='Evaluate sPRO only for best.pth; do not load or evaluate latest.pth')
    parser.add_argument('--spro-output', default=None,
                        help='Optional output path for best-only sPRO report; never changes checkpoint selection')
    args = parser.parse_args()
    if args.resume and args.mode != 'train' or (args.formal or args.best_spro_only) and args.mode != 'evaluate':
        parser.error('resume is train-only; formal is evaluate-only')
    if args.formal and args.best_spro_only:
        parser.error('--formal and --best-spro-only cannot be combined')
    if args.best_only and args.best_spro_only:
        parser.error('--best-only and --best-spro-only cannot be combined')
    config, components, prompts = configuration(args.config)
    setup_seed(config['seed'])
    # Match the experiment engineering setup; avoid CPU thread oversubscription in synthesis.
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if args.mode == 'prepare-text':
        save_embeddings(config['text_embedding_path'], config['text_weight'], device=device)
        return
    if args.mode == 'prepare':
        torch.set_num_threads(min(4, torch.get_num_threads()))
        print('Verifying existing maps and frozen features; no experiment optimization in prepare.', flush=True)
        with run_lock(config['feature_root']):
            records = inventory(config['data_root'], config['seg_root'], components)
            manifest = prepare_features(records, config, config['weight'], config['feature_root'], device)
            atomic_json(Path(config['feature_root']) / 'manifest.json', manifest)
        print(json.dumps(dict(records=len(records), counts=dict(Counter((r['category'] + '/' + r['split']) for r in records))), indent=2))
        return
    if args.mode == 'train':
        print('Verifying input manifest and feature checksums before model execution.', flush=True)
        manifest, manifest_sha = get_manifest(config, components)
    else:
        print('Loading public evaluation inputs from configured paths.', flush=True)
        manifest, manifest_sha = get_evaluation_manifest(config, components)
    protocol = dict(variant='DINOtxt_component_map_CRN_SRN_SMD_independent_v2', synthesis='LogiCo_random_existing_component_replace_no_similarity_sampling',
                    crn_loss_y=CRN_LOSS_Y,
                    gradient_clipping=dict(method='global_l2_per_module', max_norm=GRAD_CLIP_MAX_NORM,
                                           modules=['scene', 'CRN', 'SRN', 'SMD']),
                    input_fusion=dict(crn='DINOtxt_component_map_1024_to_512_then_LogiCo_autoencoder_self_attention',
                                      srn='independent_raw_DINOv3_L16_visual_features_to_LogiCo_unet_no_cross_attention',
                                      smd='shared_text_projection_1024_to_512_then_SMD_512_to_32_then_baseline_lightweight_unet_256x256',
                                      logical_fusion='pixelwise_mean(0.5*calibrated_CRN, 0.5*calibrated_SMD); SRN_structural_only',
                                      attention_heads=4,area='fraction',region_relation='removed',
                                      component_constant_scope='CRN_view_before_spatial',mean_only_bottleneck=False,
                                      deep_crn='removed',
                                      deep_srn='removed',
                                      lowpass=dict(enabled=False, crn_target='original_normal_visual_features')),
                    local_transport='nearest_valid_donor_spatial_feature_gather',
                    initialization='random_from_scratch', checkpoint_io='sync_atomic_hardlink', config=config, prompts=prompts, components=components, code_sha256=code_version(),
                    manifest_sha256=manifest_sha, selection_metrics=PROXY_METRICS, selection_tasks=TASKS,
                    precision='FP32, TF32 disabled', evaluation_every=config['evaluation_frep'],
                    torch=torch.__version__, torch_cpu_threads=torch.get_num_threads())
    # JSON-normalize tuples for equality after checkpoint / protocol file loading.
    protocol = json.loads(json.dumps(protocol))
    if args.mode == 'train':
        train(config, components, prompts, manifest['records'], protocol, device, args.resume)
        return
    with run_lock(config['run_root']):
        model = build_model(config, device, strict_resources=False)
        validation, test = loaders_for(manifest['records'], components, config, 'validation'), loaders_for(manifest['records'], components, config, 'test')
        if args.best_spro_only:
            name = 'best'
            path = Path(config['run_root']) / 'best.pth'
            destination = Path(args.spro_output) if args.spro_output else Path(config['run_root']) / 'best_spro.json'
            if destination.exists():
                raise FileExistsError(f'Refusing to overwrite {destination}')
            state = load_model_weights(path, model)
            saved_protocol = state['protocol']
            # This report-only mode was added after training. Preserve the
            # checkpoint's training code hash, while requiring every other
            # protocol field to match the current evaluator configuration.
            bilateral_estimation = state.get('bilateral_estimation', {'enabled': False})
            report = evaluate_spro_only(model, validation, test, config, path)
            report['epoch'] = state['epoch']
            report['training_code_sha256'] = saved_protocol['code_sha256']
            report['evaluator_code_sha256'] = protocol['code_sha256']
            atomic_json(destination, report)
            print(json.dumps(dict(destination=str(destination), checkpoint='best', epoch=state['epoch'],
                                  macro=report['macro']), ensure_ascii=False), flush=True)
            return
        checkpoint_names = ('best',) if args.best_only else ('best', 'latest')
        for name in checkpoint_names:
            path = Path(config['run_root']) / f'{name}.pth'
            destination = Path(config['run_root']) / f'{name}_{"formal" if args.formal else "reevaluated"}.json'
            if destination.exists():
                raise FileExistsError(f'Refusing to overwrite {destination}')
            state = load_model_weights(path, model)
            # Strict state-dict loading checks architecture compatibility. Training
            # provenance is intentionally not an evaluation prerequisite.
            saved_protocol=state.get('protocol', {})
            bilateral_estimation = state.get('bilateral_estimation', {'enabled': False})
            print(f'EVALUATION_CHECKPOINT_RESTORED: {name} epoch={state["epoch"]}', flush=True)
            report = evaluate(model, validation, test, config, formal=args.formal)
            report.update(checkpoint=name, epoch=state['epoch'], checkpoint_sha256=digest(path),
                          training_code_sha256=saved_protocol['code_sha256'],
                          evaluator_code_sha256=protocol['code_sha256'])
            atomic_json(destination, report)


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}; resume from last saved epoch')
    signal.signal(signal.SIGTERM, interrupted)
    main()
