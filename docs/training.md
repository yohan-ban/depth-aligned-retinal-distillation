# Training and feature extraction

[Overview](../README.md) · [Benchmark results](results.md) · [한국어](README.ko.md)

## Environment

Run the commands from the repository root. The reference environment uses Linux, Python 3.11, PyTorch 2.9.1, torchvision 0.24.1 and timm 1.0.26. Training uses CUDA and NCCL. The default mixed-precision setting requires BF16 support. Use `--fp16 False` to disable autocast.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main_dune.py --help
```

The tests run on CPU using synthetic inputs. They check CSV splitting, layer assignments, loss aggregation and gradient flow through all ten heads. For the layer assignment alone, `python recipes.py joint` needs only the standard library.

## Teacher checkpoints

Obtain the original checkpoints from the authors under their respective terms. Store the files under `checkpoints/` or set `TEACHER_DIR`. Only load trusted files because the training and checkpoint utilities use PyTorch deserialization.

| Teacher source | Expected filename | Expected format | Paper |
|:---|:---|:---|:---|
| [RET-CLIP](https://github.com/sStonemason/RET-CLIP) | `ret-clip.pt` | ViT-B/16 with `module.visual.` keys | [Du et al., MICCAI 2024](https://papers.miccai.org/miccai-2024/652-Paper1812.html) |
| [RETFound](https://github.com/rmaphoh/RETFound) | `RETFound_dinov2_meh.pth` | DINOv2 ViT-L/14, `teacher` key with `backbone.` prefix | [Zhou et al., Nature Communications 2026](https://www.nature.com/articles/s41467-026-70077-z) |
| [UrFound](https://github.com/yukkai/UrFound) | `urfound_mm.pth` | Multimodal ViT-B/16 encoder under `model` | [Yu et al., MICCAI 2024](https://papers.miccai.org/miccai-2024/825-Paper1942.html) |

[Teacher wrappers](../teachers/fundus_teachers.py) read intermediate outputs during the same forward pass as the final features. The 224 × 224 student crop is resized to 256 × 256 for the two patch-16 teachers. All models produce a 16 × 16 patch grid.

## Image manifest

The clinical dataset and its manifest are confidential. Use your own authorized collection of unlabeled fundus photographs. The [CSV loader](../data/fundus.py) accepts absolute paths or paths relative to the CSV location. The following example uses fictional filenames.

```csv
image_path
images/sample_001.jpg
images/sample_002.jpg
images/sample_003.jpg
images/sample_004.jpg
```

The final `FUNDUS_NVAL` rows are reserved for validation **before training shuffles the images**. For this four-row illustration set `FUNDUS_NVAL=1`. Arrange the rows to keep patients separate across splits and ensure both splits have readable images.

## Run the main experiment

```bash
export FUNDUS_CSV="$PWD/datasets/fundus.csv"
export TEACHER_DIR="$PWD/checkpoints"
export FUNDUS_NVAL=5000  # adjust for your manifest
CUDA_VISIBLE_DEVICES=0 python main_dune.py --recipe joint
```

For a short GPU check with all three checkpoints, run the following command with the same environment variables. The small batch changes the learning rate and serves only to check execution.

```bash
CUDA_VISIBLE_DEVICES=0 python main_dune.py --recipe joint \
  --batch_size_per_gpu 2 --epochs 1 --epoch_size 4 --warmup_epochs 0 \
  --saveckpt_freq 1 --num_workers 0 --output_dir runs/smoke
```

The main run uses a 12-block ViT-B/14, four register tokens, 768 channels and 224 × 224 crops. Random resized crop scale is 0.4–1.0 with color augmentation. AdamW uses weight decay 0.03 and per-parameter gradient clipping at 1.0. The seed is 18359.

With a global batch of 64, 100 epochs of 100,000 sampled images give 156,250 updates. Linear warm-up covers 10% of the schedule, followed by cosine decay. The nominal learning rate of 0.002 scales by global batch size divided by 256, giving 0.0005. When changing the number of GPUs, adjust the per-GPU batch to preserve the global batch.

### Compare experiments

```bash
python main_dune.py --recipe unaligned
python main_dune.py --recipe global-drop
python main_dune.py --recipe grouped-drop
```

The [ablation table](results.md#ablations) lists all seven settings. Each run writes to `runs/<recipe>/`. Reusing the same output directory automatically loads `checkpoint.pth` if present. Use a fresh `--output_dir` when changing settings. Inspect `args.json`, `log.txt` and `metrics_training.json` for the configuration and losses. Validation here measures distillation loss. Benchmark AUROC requires a separate downstream classifier.

### Implementation details

- Each target has a Transformer block and a linear output layer. Intermediate student features exclude register tokens. The final training output uses `last_enc_norm=False`.
- [TeacherNorm](../model/teacher_norm.py) standardizes with batch statistics during training and updates moving statistics for evaluation.
- [The objective](../model/losses.py) weights cosine distance and smooth-L1 equally, averages patch positions, then averages the class and patch terms. [Loss aggregation](../model/teacher_dropping.py) normalizes by the total number of retained image–target pairs. With joint training this is the mean over the batch and all ten targets.

## Extract features

```bash
python extract_features.py runs/joint/checkpoint.pth example.jpg --output features.npy --device cpu
```

The script loads just the student encoder from the training checkpoint, applies the 224-pixel evaluation transform and averages 256 final patch tokens. The resulting NumPy array has shape `(1, 768)`. For a linear probe, fit feature standardization on the training split and reuse those statistics for validation and testing.
