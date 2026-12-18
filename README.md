# Depth-aligned multi-layer distillation from heterogeneous retinal foundation models

**Yohan Ban and Soochahn Lee** · Kookmin University

[Results](#results) · [Quick start](#quick-start) · [Training guide](docs/training.md) · [Ablations](docs/results.md#ablations) · [한국어](docs/README.ko.md)

A single ViT-B/14 learns from **RET-CLIP, RETFound and UrFound**. Each teacher supplies its final features and selected intermediate features. We match each target to the nearest relative depth in the student, then train all ten heads together.

![Figure 1. Final-layer distillation compared with depth-aligned distillation](docs/figures/fig1-strategies.png)

**Figure 1.** Dark blocks mark the layers used for supervision. For example, student block 9 learns from RET-CLIP layer 9 and RETFound layer 17. The student runs **once per batch**. At inference, only its encoder is needed.

## Results

Across eight retinal benchmarks, the student reached **0.9090 mean linear-probing AUROC**, 1.96 percentage points above final-layer distillation. Full fine-tuning results were comparable between the two students.

| Model | Linear probing ↑ | Full fine-tuning ↑ |
|:---|---:|---:|
| RET-CLIP | 0.8761 | 0.8599 |
| RETFound (DINOv2, MEH) | 0.8462 | 0.8415 |
| UrFound | 0.8918 | 0.9027 |
| Final-layer distillation | 0.8894 | 0.9155 |
| **Depth-aligned · joint** | **0.9090** | **0.9169** |

**Where does the gain come from?** Keeping the ten teacher targets, learning rate and joint objective fixed, moving supervision from the final student block to five depth-matched blocks raised mean linear-probing AUROC from **0.8909 to 0.9090**.

These are manuscript results averaged over five evaluation seeds. [Per-dataset scores, protocols and controls](docs/results.md) explain how the comparisons were made. This repository covers distillation and feature extraction. The private training collection, weights and downstream evaluation pipelines are excluded.

## Quick start

Inspect the exact target assignments with Python alone.

```bash
python recipes.py joint
```

For training, use Python 3.11 on Linux with a CUDA-enabled PyTorch installation. Follow the [setup guide](docs/training.md) to obtain the three teacher checkpoints and prepare an unlabeled image manifest.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

export FUNDUS_CSV="$PWD/datasets/fundus.csv"
export TEACHER_DIR="$PWD/checkpoints"
CUDA_VISIBLE_DEVICES=0 python main_dune.py --recipe joint
```

Extract a 768-dimensional embedding from your trained student.

```bash
python extract_features.py runs/joint/checkpoint.pth example.jpg --output features.npy
```

## How it works

![Figure 2. Layer assignments and per-target distillation head](docs/figures/fig2-method.png)

**Figure 2.** Each selected teacher layer has its own Transformer projector and feature normalization.

1. **Select layers.** Probe frozen teachers on five selection datasets. Keep any intermediate layer that tops at least one dataset for its teacher, plus all three final layers. [Figure 3](docs/results.md#selecting-intermediate-layers) shows the layer sweep.
2. **Align depths.** For teacher layer $l$ in a model of depth $D$, use student block $s(l)=\lfloor 12l/D+0.5\rfloor$. Indices start at one. [Experiment definitions](recipes.py) implement the rule with integer arithmetic. [View all ten assignments](docs/alignment.svg).
3. **Distill jointly.** [Forward hooks](model/dune.py) cache blocks 7, 9, 10 and 11. Block 12 supplies the final output directly. Each [projector](model/projector/tp.py) transforms its selected features into the corresponding teacher space. [Cosine and smooth-L1 losses](model/losses.py) supervise both class and patch tokens.
4. **Keep the encoder.** The projectors and teachers are used only during training. [Feature extraction](extract_features.py) averages the final patch tokens.

## What does the student retain?

![Figure 4. Fundus input and patch-token PCA maps of RET-CLIP, RETFound, UrFound and the student](docs/figures/fig4-pca.png)

**Figure 4.** The student map shows the optic disc, a large lesion region and major vessels in the same image. PCA was computed separately for each model, so colors cannot be compared across panels. The panels visualize features. They do not provide segmentation labels.

## Citation

```bibtex
@unpublished{ban_depth_aligned,
  title  = {Depth-aligned multi-layer distillation from heterogeneous retinal foundation models},
  author = {Ban, Yohan and Lee, Soochahn},
  note   = {Manuscript}
}
```

## Acknowledgements and license

### Research support and data availability

We thank **Seoul National University Bundang Hospital (SNUBH)** for supporting this research by providing the fundus photographs used for student distillation. To protect patient privacy and maintain medical data security, we keep the clinical dataset and its image manifest confidential. Neither is available for public download.

This work was supported by a National Research Foundation of Korea (NRF) grant funded by the Korean government (MSIT, RS-2026-25522067).

### Pretrained teacher models

We thank the authors of the following retinal foundation models for making their pretrained weights available. We froze all three encoders and used their intermediate and final features as ten distillation targets.

| Teacher and source code | Variant used | Pretraining objective | Original paper |
|:---|:---|:---|:---|
| [RET-CLIP](https://github.com/sStonemason/RET-CLIP) | ViT-B/16 | Contrastive learning with retinal images and clinical reports | [Du et al., MICCAI 2024](https://papers.miccai.org/miccai-2024/652-Paper1812.html) |
| [RETFound](https://github.com/rmaphoh/RETFound) | ViT-L/14, MEH | DINOv2 self-distillation | [Zhou et al., Nature Communications 2026](https://www.nature.com/articles/s41467-026-70077-z) |
| [UrFound](https://github.com/yukkai/UrFound) | ViT-B/16, multimodal | Knowledge-guided masked modeling | [Yu et al., MICCAI 2024](https://papers.miccai.org/miccai-2024/825-Paper1942.html) |

We do not redistribute the teacher weights. See the [checkpoint guide](docs/training.md#teacher-checkpoints) for the expected files and consult each project's terms before use.

### Code attribution and license

We adapted the student encoder, Transformer projectors and training framework from [DUNE](https://github.com/naver/dune) by Sariyildiz et al. (CVPR 2025). The datasets listed in the [original DUNE acknowledgements](ACKNOWLEDGEMENTS.txt) belong to the upstream project. We used none of them to train or evaluate our retinal student.

The DUNE-derived code retains the [NAVER non-commercial license](LICENSE). Files carrying Meta's Apache 2.0 notice retain their [Apache 2.0 license](licenses/Apache-2.0.txt).
