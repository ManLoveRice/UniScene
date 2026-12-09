from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS'] = '8'
from pathlib import Path
from PIL import Image
import numpy as np
import random
import math
from tqdm import tqdm
import cv2
import argparse
import yaml
from typing import Sequence, List, Tuple


def gen_crops(h: int, w: int) -> List[Tuple[int, int, int, int]]:

    def extract_starts(image_size, patch_size, stride):
        if image_size <= patch_size:
            starts = [0, ]
        else:
            starts = list(range(0, image_size, stride))
            for i in range(len(starts)):
                if starts[i] + patch_size > image_size:
                    starts[i] = image_size - patch_size
            starts = sorted(set(starts), key=starts.index)
        return starts

    AREA_FRACS = [0.1, 0.5, 1.0]
    STRIDE_RATIO = 0.5
    crops = []

    for af in AREA_FRACS:
        side = max(16, int(round(math.sqrt(af) * min(h, w))))  # >= 16
        stride = max(8, int(round(side * STRIDE_RATIO)))  # >= 8

        y_starts_list = extract_starts(h, side, stride)
        x_starts_list = extract_starts(w, side, stride)
        for x in x_starts_list:
            for y in y_starts_list:
                crops.append([x, y, x+side, y+side])

    return crops


def aggregate_features(model, preprocess, pil_img: Image.Image, batch_size):
    H, W = pil_img.height, pil_img.width

    post_fmap, post_hits = None, torch.zeros((H, W), device=device)
    per_fmap, per_hits = None, torch.zeros((H, W), device=device)

    crop_images = []
    points = []

    for (x0, y0, x1, y1) in gen_crops(H, W):
        crop = pil_img.crop((x0, y0, x1, y1))
        crop_t = preprocess(crop).unsqueeze(0).to(device)
        crop_images.append(crop_t)
        points.append([x0, y0, x1, y1])
    crop_images = torch.cat(crop_images)

    post_toks = []
    per_toks = []

    for chunk_crop_images in torch.split(crop_images, split_size_or_sections = batch_size if batch_size != -1 else crop_images.shape[0], dim=0):
        chunk_post_toks, chunk_per_toks = encode_patches(model, chunk_crop_images)
        post_toks.append(chunk_post_toks)
        per_toks.append(chunk_per_toks)

    post_toks = torch.cat(post_toks)
    per_toks = torch.cat(per_toks)

    for point, post_tok, per_tok in zip(points, post_toks, per_toks):

        if post_fmap is None:
            post_fmap = torch.zeros((post_tok.size(1), H, W), device=device)

        if per_fmap is None:
            per_fmap = torch.zeros((per_tok.size(1), H, W), device=device)

        x0, y0, x1, y1 = point

        P = post_tok.size(0)

        w_p = int(round(math.sqrt(P)))
        if P % w_p != 0:
            for w_p in range(w_p, 0, -1):
                if P % w_p == 0:
                    break
        h_p = P // w_p

        post_grid = post_tok.movedim(1, 0).reshape(post_fmap.size(0), h_p, w_p)
        post_grid = \
        F.interpolate(post_grid.unsqueeze(0), size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0]
        post_fmap[:, y0:y1, x0:x1] += post_grid
        post_hits[y0:y1, x0:x1] += 1

        P = per_tok.size(0)

        w_p = int(round(math.sqrt(P)))
        if P % w_p != 0:
            for w_p in range(w_p, 0, -1):
                if P % w_p == 0:
                    break
        h_p = P // w_p

        per_grid = per_tok.movedim(1, 0).reshape(per_fmap.size(0), h_p, w_p)
        per_grid = F.interpolate(per_grid.unsqueeze(0), size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[
            0]
        per_fmap[:, y0:y1, x0:x1] += per_grid
        per_hits[y0:y1, x0:x1] += 1

    return post_fmap / post_hits.clamp(min=1), per_fmap / per_hits.clamp(min=1)



def build_text_embeddings(model, tokenizer, class_names: Sequence[str], prompt_templates) -> torch.Tensor:
    prompts, owners = [], []
    for c_idx, name in enumerate(class_names):
        for tpl in prompt_templates:
            prompts.append(tpl.format(name))
            owners.append(c_idx)
    toks = tokenizer.tokenize(prompts).to(device)
    embs = model.encode_text(toks)[:, 1024:]
    C, D = len(class_names), embs.size(1)
    agg = torch.zeros(C, D, device=embs.device)
    cnt = torch.zeros(C, device=embs.device)
    for i, c in enumerate(owners):
        agg[c] += embs[i]
        cnt[c] += 1
    return F.normalize(agg / cnt.unsqueeze(1), p=2, dim=1)  # [C, D]


def encode_patches(model, img_tensor: torch.Tensor):
    with torch.no_grad():
        image_class_tokens, image_patch_tokens, backbone_patch_tokens = model.encode_image_with_patch_tokens(img_tensor)
    return image_patch_tokens, backbone_patch_tokens

def get_connected_areas(mask):
    mask = mask.astype(np.uint8)
    retval, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = []
    sizes = []
    for id, (x, y, h, w, s) in enumerate(stats[1:]):
        area = np.zeros_like(mask)
        area[labels == (id + 1)] = 1
        areas.append(area)
        sizes.append(s)
    return areas, sizes


def get_neighborhood_id(target_mask, seg_map, r=4):
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    dilated = cv2.dilate(target_mask, kernel, iterations=1)
    neighborhoods = seg_map[np.logical_xor(target_mask, dilated)]
    values, counts = np.unique(neighborhoods, return_counts=True)
    return values[np.argmax(counts)]


def remove_small_holes(seg_map, threshold=1e-3):
    H, W = seg_map.shape
    seg_map = seg_map.copy().astype(np.uint8)
    id_list = np.unique(seg_map)

    for id in id_list:
        mask = np.zeros_like(seg_map).astype(np.uint8)
        mask[seg_map == id] = 1
        areas, sizes = get_connected_areas(mask)
        for area, size in zip(areas, sizes):
            if size < int(H * W * threshold):
                replace_id = get_neighborhood_id(area, seg_map)
                seg_map[area.astype(bool)] = replace_id
    return seg_map


def main(args):
    global torch, F, device, dinov3_vitl16_dinotxt_tet1280d20h24l, make_classification_eval_transform
    import torch
    import torch.nn.functional as F
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    from dinov3.data.transforms import make_classification_eval_transform
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_grad_enabled(False)
    random.seed(0)
    torch.manual_seed(0)

    category = args.category
    config_path = Path(__file__).resolve().parent / 'configs/segmentations/mvtec_loco' / f'{category}.yaml'
    with config_path.open() as f:
        config = yaml.safe_load(f)
    if args.batch_size <= 0:
        raise ValueError('--batch_size must be a positive integer')
    if not Path(args.vision_weight).is_file():
        raise FileNotFoundError(f'DINOv3 visual checkpoint not found: {args.vision_weight}')
    if not Path(args.text_weight).is_file():
        raise FileNotFoundError(f'dino.txt checkpoint not found: {args.text_weight}')

    model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
        pretrained=False, vision_backbone_pretrained_path=args.vision_weight,
        txt_backbone_pretrained_path=args.text_weight,
        bpe_path_or_url=str(Path(__file__).resolve().parent / 'dinov3/bpe_simple_vocab_16e6.txt'))


    model = model.to(device)
    model.eval()

    preprocess = make_classification_eval_transform(resize_size=config['image_size'], crop_size=config['image_size'])

    text_emb = build_text_embeddings(model, tokenizer, config['prompts'], config['prompt_templates'])

    category_root = Path(args.data_root) / category
    train_root = category_root / 'train'
    if not train_root.is_dir():
        raise FileNotFoundError(f'Missing training directory: {train_root}')
    normal_train_root = train_root / 'good'
    if not normal_train_root.is_dir():
        raise FileNotFoundError(f'Missing normal-only clustering directory: {normal_train_root}')
    image_files = sorted(p for p in normal_train_root.iterdir() if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'})
    cluster_sample_num = config['cluster_sample_num'] if args.cluster_sample_num is None else args.cluster_sample_num
    if cluster_sample_num <= 0:
        raise ValueError('--cluster_sample_num must be positive')
    if len(image_files) < cluster_sample_num:
        raise ValueError(f'{category} needs at least {cluster_sample_num} normal train images for clustering; found {len(image_files)}')
    cluster_samples = random.sample([str(p) for p in image_files], cluster_sample_num)

    comp_names = config['prompts']
    if len(comp_names) < 2:
        raise ValueError('Segmentation-map generation requires at least two configured components')
    output_root = Path(args.output_root) / category
    splits = ('train', 'validation', 'test')
    all_files = []
    for split in splits:
        split_root = category_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f'Missing split directory: {split_root}')
        files = sorted(p for p in split_root.glob('*/*') if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'})
        if not files:
            raise ValueError(f'No images found under {split_root}')
        all_files.extend((split, image) for image in files)
    existing = [output_root / split / image.parent.name / (image.stem + '.png')
                for split, image in all_files if (output_root / split / image.parent.name / (image.stem + '.png')).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f'{len(existing)} map(s) already exist under {output_root}; pass --overwrite to replace them')

    feat_sums = {i: None for i in range(len(comp_names))}
    feat_counts = {i: 0 for i in range(len(comp_names))}

    for file in tqdm(cluster_samples, desc='Starting Clustering: {}-{}'.format('mvtec_loco', category)):

        pil_img = Image.open(file).convert("RGB").resize((config['image_size'], config['image_size']))
        fmap_post, fmap_per = aggregate_features(model, preprocess, pil_img, args.batch_size)

        fmap_post = fmap_post.permute(1, 2, 0).view((config['image_size'] * config['image_size'], -1))
        fmap_post = F.normalize(fmap_post.float(), p=2, dim=1)
        pred_map = (fmap_post @ text_emb.T)

        pred_map = pred_map.permute(1, 0).view((-1, config['image_size'], config['image_size'])).cpu().numpy()
        pred_map_idx = pred_map.argmax(0)

        for idx in range(len(comp_names)):
            mask_idx = (pred_map_idx == idx)
            if np.mean(mask_idx) >= config['area_threshold']:
                score = pred_map[idx][mask_idx]
                feat = fmap_per[:, mask_idx]
                n = min(score.shape[0], max(1, int(score.shape[0] * config['topk'])))
                indexes = np.argpartition(score, score.shape[0] - n)[-n:]
                selected_sum = feat[:, indexes].sum(dim=1).cpu()
                if feat_sums[idx] is None:
                    feat_sums[idx] = selected_sum
                else:
                    feat_sums[idx] += selected_sum
                feat_counts[idx] += n

    feat_memory_bank = {
        idx: feat_sums[idx] / feat_counts[idx]
        for idx in feat_sums
        if feat_counts[idx] > 0
    }
    if len(feat_memory_bank) != len(comp_names):
        missing = sorted(set(range(len(comp_names))) - set(feat_memory_bank))
        raise RuntimeError(f"No clustering features collected for component indices: {missing}")

    centers = torch.stack([feat_memory_bank[key] for key in feat_memory_bank]).to(device)

    for split in splits:
        src_root = category_root / split
        files = sorted(p for p in src_root.glob('*/*') if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'})

        save_root = output_root / split
        save_root.mkdir(parents=True, exist_ok=True)

        for file in tqdm(files, ncols=110, desc='Segmentation: {}-{}-{}'.format('mvtec_loco', category, split)):
            pil_img = Image.open(file).convert("RGB").resize((config['image_size'], config['image_size']))
            _, fmap_per = aggregate_features(model, preprocess, pil_img, args.batch_size)  # (C,H,W)

            fmap_per = fmap_per.reshape((-1, config['image_size'] * config['image_size'])).transpose(1, 0)
            seg_map = torch.argmin(torch.cdist(fmap_per, centers), dim=-1).reshape((config['image_size'], config['image_size'])).cpu().numpy()
            seg_map = remove_small_holes(seg_map, threshold = config['remove_small_holes_threshold'])

            class_name = file.parent.name
            seg_example_root = save_root / class_name
            seg_example_root.mkdir(parents=True, exist_ok=True)

            pi = Image.fromarray(seg_map.astype(np.uint8), 'P')
            pi.putpalette(config['palette'])
            pi.save(seg_example_root / f'{file.stem}.png')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Generate LogiCo MVTec LOCO component maps from raw images.')
    parser.add_argument('--data_root', required=True, help='Directory directly containing the five category folders.')
    parser.add_argument('--output_root', required=True, help='External map root; outputs are <output_root>/<category>/<split>/<kind>.')
    parser.add_argument('--vision_weight', required=True, help='DINOv3-L/16 visual checkpoint path.')
    parser.add_argument('--text_weight', required=True, help='dino.txt checkpoint path.')
    parser.add_argument('--category', required=True, choices=('breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors'))
    parser.add_argument('--batch_size', type=int, default=1, help='Number of image crops encoded together; must be positive.')
    parser.add_argument('--cluster_sample_num', type=int, default=None, help='Optional smoke-test override; omit for the published category protocol.')
    parser.add_argument('--overwrite', action='store_true', help='Explicitly replace maps already present for this category.')
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error('--batch_size must be a positive integer')
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()
    if data_root == output_root or data_root in output_root.parents or output_root in data_root.parents:
        parser.error('--data_root and --output_root must be disjoint external directories')
    return args


if __name__ == "__main__":
    main(parse_args())
