# EMC

Code for **EMC** (open-world incremental object detection with a frozen DINOv2 backbone, SAM2 proposals, three-channel prototype learning, and Self-Adaptive Category Discovery).

The package name `sam2_dinov2_memo` is retained for compatibility with the training scripts and checkpoints.

## Repository layout

- `sam2_dinov2_memo/` — model, proposal generation, prototype libraries, SACD, losses, training and evaluation entry points.
- `config/config.py` — model and dataset configuration.
- `data/` — dataset helpers for the OWOD protocol.
- `utils/logger.py` — distributed logging helper.
- `evaluate_ore.py` — ORE metrics implementation.
- `checkpoints/thingness_prior_v4_dual_mlp.pt` — frozen dual-view thingness prior used by the model.

## Setup

Install PyTorch and the Python dependencies, then install [SAM2](https://github.com/facebookresearch/sam2) so that the `sam2` package and its Hydra configuration are importable:

```bash
pip install -r requirements.txt
```

Place the external weights at the paths expected by `config/config.py`:

```text
weights/
  dinov2_vitl14_pretrain.pth     # DINOv2 ViT-L/14 backbone weights
  sam2_hiera_large.pt            # SAM2 Hiera-Large checkpoint
```

The dual-view thingness prior is included at `checkpoints/thingness_prior_v4_dual_mlp.pt` and is loaded by default (`THINGNESS_PRETRAIN` in `config/config.py`).

## Data layout

The default paths in `config/config.py` assume:

```text
datasets_coco_voc/
  coco/
    images/{train,val}/
    annotations/{train,val}/
  VOC07+12/
    JPEGImages/
    Annotations/
    test/JPEGImages/
    test/Annotations/
OWOD_ImageSets/OWOD_imagesets/
```

`--imagesets` can be used to point the training script to another imageset directory, and `--manifest` can be used to provide an evaluation manifest.

## Training

```bash
PYTHONPATH=$PWD python sam2_dinov2_memo/train_sam2_dinov2.py \
    --benchmark m-owodb --tasks 1,2,3,4 \
    --save-dir checkpoints/sam2_dinov2
```

Use `--benchmark s-owodb` for S-OWODB. To continue a sequence from the checkpoint of the previous task, pass `--resume <checkpoint>`.

## Evaluation

```bash
PYTHONPATH=$PWD python sam2_dinov2_memo/eval_sam2_dinov2.py \
    --ckpt checkpoints/sam2_dinov2/task1_final.pth \
    --benchmark m-owodb --task 1 --manifest /path/to/manifest.json
```

`--dump-instance-json` exports unknown instances for Purity/NMI/ARI analysis.
