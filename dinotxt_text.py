"""Build and validate frozen dino.txt component prompt embeddings."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import torch
import yaml

ROOT = Path(__file__).resolve().parent
CATEGORIES = ('breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prompt_configs():
    return {c: yaml.safe_load((ROOT/'configs/segmentations/mvtec_loco'/f'{c}.yaml').read_text())
            for c in CATEGORIES}


@torch.no_grad()
def build_embeddings(weight_path, device='cuda:0'):
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
        pretrained=False, txt_backbone_pretrained_path=str(weight_path),
        bpe_path_or_url=str(ROOT/'dinov3/bpe_simple_vocab_16e6.txt'))
    model.to(device).eval()
    configs = prompt_configs()
    max_components = max(len(configs[c]['prompts']) for c in CATEGORIES)
    result = torch.zeros(len(CATEGORIES), max_components, 1024, dtype=torch.float32)
    source = {}
    for ci, category in enumerate(CATEGORIES):
        config = configs[category]
        for pi, prompt in enumerate(config['prompts']):
            strings = [template.format(prompt) for template in config['prompt_templates']]
            tokens = tokenizer.tokenize(strings).to(device)
            embedding = model.encode_text(tokens)[:, 1024:]
            if embedding.ndim != 2 or embedding.shape != (len(strings), 1024):
                raise ValueError(f'Unexpected DINOtxt output for {category}/{prompt}: {tuple(embedding.shape)}')
            vector = embedding.mean(0)
            vector = torch.nn.functional.normalize(vector, dim=0)
            if not torch.isfinite(vector).all():
                raise ValueError(f'Nonfinite prompt vector: {category}/{prompt}')
            result[ci, pi] = vector.cpu()
        source[category] = {'prompts': config['prompts'], 'templates': config['prompt_templates']}
    del model
    return result, dict(version='dinotxt_l16_component_prompts_v1', categories=CATEGORIES,
                        feature_dim=1024, weight_sha256=sha256(weight_path), prompt_source=source)


def save_embeddings(path, weight_path, device='cuda:0'):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite text embeddings: {path}')
    embeddings, metadata = build_embeddings(weight_path, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='text-', suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save({'embeddings': embeddings, 'metadata': metadata}, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps({'path': str(path), 'shape': list(embeddings.shape), **metadata}, ensure_ascii=False), flush=True)


def load_embeddings(path, weight_path=None, strict=True):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    vectors = payload.get('embeddings') if isinstance(payload, dict) else payload
    max_components = max(len(prompt_configs()[category]['prompts']) for category in CATEGORIES)
    if (not isinstance(vectors, torch.Tensor) or vectors.ndim != 3 or
            vectors.shape[0] != len(CATEGORIES) or vectors.shape[1] < max_components or
            vectors.shape[2] != 1024):
        raise ValueError(f'DINOtxt embeddings must have shape [5, >= {max_components}, 1024]')
    if strict:
        if not isinstance(payload, dict) or 'metadata' not in payload or weight_path is None:
            raise ValueError('Strict embedding loading requires metadata and the source weight path')
        metadata = payload['metadata']
        expected = dict(version='dinotxt_l16_component_prompts_v1', categories=CATEGORIES,
                        feature_dim=1024, weight_sha256=sha256(weight_path),
                        prompt_source={c: {'prompts': prompt_configs()[c]['prompts'],
                                           'templates': prompt_configs()[c]['prompt_templates']}
                                       for c in CATEGORIES})
        if metadata != expected:
            raise ValueError('DINOtxt component embedding provenance mismatch')
    if not torch.isfinite(vectors).all():
        raise ValueError('Nonfinite DINOtxt embeddings')
    return vectors
