# DINOtxt Shared-Scene LogiCo

Research code for a five-category shared-scene anomaly detector on MVTec LOCO AD. The project uses one shared CRN/SRN/SMD model across `breakfast_box`, `juice_bottle`, `pushpins`, `screw_bag`, and `splicing_connectors`.

## Method

- A frozen DINOv3-L/16 encoder produces 512-channel, stride-8 visual features from 512 x 512 images.
- Frozen dino.txt component-prompt embeddings and the category's prompt-derived segmentation map condition the shared CRN and SMD paths. The SRN receives the original visual features.
- Logical inference fuses calibrated CRN and SMD scores with an equal-weight mean, `0.5 * CRN + 0.5 * SMD`; structural inference uses the calibrated SRN score.
- Training uses normal training images and the configured synthetic component-map operations. `crn_loss_y` is fixed at **4**; configuration validation rejects other values.

The detector weights are shared across categories, but the front end still uses category-specific prompts, prompt embeddings, and segmentation maps. This is not an end-to-end category-independent pipeline.

## Environment and data

Use Python with PyTorch, torchvision, and the packages in `requirements.txt`. Install a PyTorch/torchvision pair compatible with the available CUDA runtime before installing the remaining requirements. The commands below assume the repository root as the current directory.

No dataset, segmentation map, feature cache, pretrained weight, or checkpoint is stored in this Git repository. Keep these larger artifacts outside the checkout. The public evaluator expects `data_root` to point at the directory that directly contains the five category folders:

```text
<data_root>/
├── breakfast_box/
│   ├── train/good/                 # normal training images
│   ├── validation/good/            # normal calibration images
│   ├── test/good/
│   ├── test/logical_anomalies/
│   ├── test/structural_anomalies/
│   └── ground_truth/
│       ├── logical_anomalies/<image_stem>/*.png
│       └── structural_anomalies/<image_stem>/*.png
├── juice_bottle/
├── pushpins/
├── screw_bag/
└── splicing_connectors/
```

The same relative split/kind/image layout is required for maps. A map is a single-channel PNG with the same image stem (the generator writes `.png` even when a source image uses `.jpg`); its integer component IDs must be valid for that category's prompts in `configs/segmentations/mvtec_loco/`.

```text
<seg_root>/
└── <category>/<split>/<kind>/<same_image_filename>.png
```

For a precomputed visual-feature package, set `feature_root` to its root. It must contain `manifest.json` plus the referenced feature files. Each feature is a finite `float32` NumPy array of shape `[512, 64, 64]`. A portable evaluation manifest has records like:

```json
{
  "records": [
    {
      "category": "breakfast_box",
      "split": "validation",
      "kind": "good",
      "image": "/producer/path/000.png",
      "feature": "breakfast_box/validation/good/000.npy"
    }
  ]
}
```

`image` is matched by filename under `data_root`; feature paths are resolved under `feature_root`, so the producer's absolute paths need not exist on your machine. Evaluation needs validation and test records for every category; training additionally needs all normal training records. The repository currently has no hosted feature-package URL. If you receive a feature archive from the authors or another source, unpack it under `feature_root` and preserve its manifest-to-file mapping.

## Prepare inputs

Copy the example config and set the external paths for your machine:

```bash
cp configs/default.yaml configs/local.yaml
```

Edit these keys in `configs/local.yaml`:

- `data_root`: directory directly containing the five category folders above.
- `seg_root`: directory directly containing the five category folders of maps above.
- `feature_root`: feature cache/package root; `prepare` writes its manifest here.
- `weight`: DINOv3-L/16 checkpoint, needed only when extracting visual features.
- `text_weight`: dino.txt checkpoint, needed only when generating text embeddings.
- `text_embedding_path`: path to `component_text_embeddings.pt`.
- `run_root`: existing checkpoint directory for evaluation, or a new empty directory for training.

### Generate segmentation maps

The complete LogiCo map generator is included as `generate_segmentation_maps.py` and uses the five prompt/config files shipped in `configs/segmentations/mvtec_loco/`. It starts from raw images and the official DINOv3-L/16 and dino.txt checkpoints. Keep both checkpoints outside this repository. The generator reads `train`, `validation`, and `test` images but uses only a fixed-size random sample from `train/good` to build component centers; it does not read anomaly labels or ground-truth masks.

Run once for each category (replace paths with your local paths):

```bash
for category in breakfast_box juice_bottle pushpins screw_bag splicing_connectors; do
  python generate_segmentation_maps.py \
    --data_root /path/to/datasets/mvtec_loco \
    --output_root /path/to/segmentation_maps/mvtec_loco \
    --vision_weight /path/to/pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
    --text_weight /path/to/pretrain/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth \
    --category "$category" \
    --batch_size 1
done
```

`data_root` directly contains the five category directories, matching the dataset layout above. Maps are written to:

```text
<output_root>/<category>/<train|validation|test>/<kind>/<image_stem>.png
```

Set `seg_root` in `configs/local.yaml` to the same `output_root`. The script refuses to overwrite existing maps unless `--overwrite` is explicitly passed. It also refuses missing splits, empty image directories, too few normal training images for the category's configured clustering sample count, invalid batch sizes, and components for which no clustering features were collected. The optional `--cluster_sample_num` override is only for a smoke run; omit it for the configured reproduction protocol. Generate all five categories before running `prepare`.

If you prefer not to generate maps locally, place a compatible precomputed map package in this same layout and point `seg_root` to it.

### Generate text embeddings and visual features

Text embeddings are generated by this repository's `prepare-text` command, using the prompt definitions shipped in this repository:

```bash
python train.py prepare-text --config configs/local.yaml
```

This writes the configured `text_embedding_path` and refuses to overwrite an existing file. For an evaluation-only setup, you can instead provide a compatible `component_text_embeddings.pt` and point `text_embedding_path` to it.

After the dataset and maps are in place, extract the frozen DINOv3-L/16 features and create the training manifest. This reuses the source project feature recipe: 512×512 input, layer 23, stride 8, 512 channels, FP32, aggregate multi-crop features, with padding disabled:

```bash
python train.py prepare --config configs/local.yaml
```

`prepare` validates the dataset/maps, extracts features with the configured DINOv3 checkpoint, then writes `manifest.json` and content-addressed `.npy` files under `feature_root`. It does **not** create segmentation maps. This is the supported path for producing a training-ready feature manifest. The training command verifies the manifest's extraction configuration and the dataset/map/feature checksums; an arbitrary downloaded feature package can be used for public evaluation, but is not automatically accepted by training unless it has the compatible training signature and checksums.

## Fast paths

### Evaluate the published run007 checkpoint

Obtain `best.pth` from the authorized artifact source; it is not hosted in this repository. Configure `run_root` as the directory containing `best.pth`, set the dataset/map/feature/text-embedding paths, and run:

```bash
python train.py evaluate --config configs/local.yaml --best-only
```

For this path, the feature package must include the validation and test features for all five categories and a portable `manifest.json`. Training records are not needed. The report is written under `run_root`; evaluation does not overwrite the checkpoint. The recorded run007 best checkpoint is epoch 185 with SHA-256 `7071369fbeaa9e934a6ef95c8d80f2af222107d9c5953868d2e3ea425f374612`.

### Train from prepared inputs

After `prepare-text` and `prepare`, set `run_root` to a new, empty directory (never the run007 directory), then run:

```bash
python train.py train --config configs/local.yaml
python train.py evaluate --config configs/local.yaml --best-only
```

Training uses normal training images, validation normals for calibration, and the configured synthetic component-map operations. It runs the configured full training schedule; precomputed features skip feature extraction, not model optimization. `crn_loss_y` is fixed at **4** and logical inference uses the equal-weight mean, `0.5 * CRN + 0.5 * SMD`.

## Reports and tests

`evaluate --best-only` reads only `best.pth`; without that flag, evaluation reads both `best.pth` and `latest.pth`. Formal metrics including sPRO are enabled with `python train.py evaluate --formal --best-only`. Reports are written into `run_root` and existing report files are not overwritten. `train` refuses to overwrite an existing run unless `--resume` is explicitly supplied.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## Checkpoint provenance

The referenced run007 checkpoint is an external research artifact, not part of this repository. Its recorded epoch is 185 and its training protocol records `crn_loss_y=4`. A successful strict state-dict load verifies architecture/key/shape compatibility; it does not establish evaluation reproducibility or training-resume compatibility.

## Licenses

Project-authored code is provided under Apache-2.0 in `LICENSE`. The included DINOv3 source and related DINO materials are subject to Meta's separate terms in `dinov3/LICENSE.md`; that license must accompany redistributed DINOv3 materials. Check the licenses and terms of dino.txt weights, datasets, and other external resources separately before redistribution.
