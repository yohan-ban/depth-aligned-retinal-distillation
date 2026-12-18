# Eight retinal benchmarks

[Overview](../README.md) · [Training](training.md) · [Ablations](#ablations)

The tables reproduce the manuscript's test macro-AUROC values. Each student was distilled once. Downstream results average five evaluation seeds using the RETFound splits. **Mean5** covers the first five datasets, which informed layer selection. **Mean8** also includes JSIEC, OCTID and Retina, held out from that selection. Bold marks the best score per row.

## Selecting intermediate layers

![Figure 3. Layer-wise linear probing for RET-CLIP, RETFound and UrFound](figures/fig3-layer-probing.png)

**Figure 3.** The layer sweep used ten seeds. Markers show the best layer per dataset. The dashed curve averages all eight datasets. Selection used only the first five. The shaded bands identify the seven selected intermediate layers.

| Teacher | Intermediate layers | Final layer | Student blocks in the same order |
|:---|:---|---:|:---|
| RET-CLIP | 7, 9, 10 | 12 | 7, 9, 10, 12 |
| RETFound | 17, 19, 21 | 24 | 9, 10, 11, 12 |
| UrFound | 11 | 12 | 11, 12 |

For linear probing, the frozen encoder's mean patch features were standardized with training-set statistics. A linear head was trained for 50 epochs at a learning rate of 0.001. For full fine-tuning, all weights were trained for 50 epochs with layer-wise decay 0.65, weight decay 0.05 and drop path 0.2. The base rate was selected for each model and dataset using validation AUROC over 0.00025, 0.0005, 0.001, 0.0025 and 0.005 with one seed.

## Linear probing

| Benchmark | RET-CLIP | RETFound | UrFound | Final layer only | Joint |
|:---|---:|---:|---:|---:|---:|
| APTOS2019 | 0.9248 | 0.9078 | 0.9417 | 0.9398 | **0.9449** |
| IDRiD | 0.7816 | 0.7504 | 0.8106 | 0.8020 | **0.8117** |
| Glaucoma Fundus | 0.9085 | 0.9158 | 0.9306 | 0.9335 | **0.9462** |
| PAPILA | 0.7647 | 0.7359 | 0.8105 | 0.8068 | **0.8287** |
| MESSIDOR2 | 0.8307 | 0.7932 | 0.8507 | 0.8563 | **0.8919** |
| JSIEC | 0.9884 | 0.9747 | 0.9895 | 0.9911 | **0.9948** |
| OCTID | 0.9562 | 0.9474 | **0.9878** | 0.9756 | 0.9872 |
| Retina | 0.8534 | 0.7441 | 0.8134 | 0.8101 | **0.8664** |
| Mean5 ± SD | 0.8421 ± 0.0048 | 0.8206 ± 0.0078 | 0.8688 ± 0.0045 | 0.8677 ± 0.0038 | **0.8847 ± 0.0032** |
| Mean8 | 0.8761 | 0.8462 | 0.8918 | 0.8894 | **0.9090** |

## Full fine-tuning

| Benchmark | RET-CLIP | RETFound | UrFound | Final layer only | Joint |
|:---|---:|---:|---:|---:|---:|
| APTOS2019 | 0.9166 | 0.9016 | 0.9462 | 0.9526 | **0.9589** |
| IDRiD | 0.7930 | 0.7344 | 0.8180 | 0.8007 | **0.8486** |
| Glaucoma Fundus | 0.8649 | 0.8977 | 0.9556 | 0.9525 | **0.9588** |
| PAPILA | 0.7344 | 0.7818 | 0.7905 | **0.8463** | 0.7766 |
| MESSIDOR2 | 0.8307 | 0.7937 | 0.8778 | 0.8996 | **0.9108** |
| JSIEC | 0.9839 | 0.9661 | 0.9894 | 0.9944 | **0.9958** |
| OCTID | 0.9307 | 0.9162 | **0.9963** | 0.9835 | 0.9790 |
| Retina | 0.8247 | 0.7406 | 0.8475 | 0.8944 | **0.9072** |
| Mean5 ± SD | 0.8279 ± 0.0030 | 0.8218 ± 0.0074 | 0.8776 ± 0.0075 | 0.8903 ± 0.0069 | **0.8907 ± 0.0053** |
| Mean8 | 0.8599 | 0.8415 | 0.9027 | 0.9155 | **0.9169** |

## Ablations

These are Table 2 linear-probing results. Pass the recipe name to `python main_dune.py --recipe`. The nominal learning rates below follow the original launch scripts. The three layer-selection runs use 0.003, while the manuscript's general setup describes 0.002. For a controlled test of depth alignment, compare **unaligned** and **joint**.

| Recipe | Targets | Student blocks | Loss aggregation | Nominal LR | Mean5 | Mean8 |
|:---|---:|:---|:---|---:|---:|---:|
| `final-only` | 3 | 12 | Global drop | 0.003 | 0.8677 | 0.8894 |
| `six-final` | 6 | 12 | Global drop | 0.003 | 0.8638 | 0.8864 |
| `ten-final` | 10 | 12 | Global drop | 0.003 | 0.8628 | 0.8848 |
| `unaligned` | 10 | 12 | Joint | 0.002 | 0.8651 | 0.8909 |
| `joint` | 10 | 7, 9, 10, 11, 12 | Joint | 0.002 | 0.8847 | **0.9090** |
| `global-drop` | 10 | 7, 9, 10, 11, 12 | Global drop | 0.002 | 0.8782 | 0.8992 |
| `grouped-drop` | 10 | 7, 9, 10, 11, 12 | Grouped drop | 0.002 | **0.8875** | 0.9082 |

The six-target variant adds layers 7, 17 and 11 from RET-CLIP, RETFound and UrFound respectively. Global drop retains the highest-loss target per image and independently drops each other target with probability 0.5. Grouped drop applies that rule within each student block. Joint training keeps every target active.

The aligned and unaligned joint runs obtained Mean8 scores of 0.9090 ± 0.0022 and 0.8909 ± 0.0023. The smaller full fine-tuning gap between joint and final-layer distillation (0.9169 versus 0.9155) falls within the reported seed variation.
