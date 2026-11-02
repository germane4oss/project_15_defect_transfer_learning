# Project 15 - Defect Detection with Transfer Learning (Solder Joint CNN)

A factory wants a vision model for solder-joint defects on a **new product line** that has almost no labeled images, while its archive holds thousands of labeled images from an **older line**. This project builds the target CNN under that constraint and measures what each recipe actually buys: training from scratch, augmentation, frozen transfer from the legacy archive, and full fine-tuning.

## What this project answers
- How much accuracy does transfer from a related source task buy when the target task has only 40 labeled images per class?
- Does classic augmentation close the gap when no source data exists?
- Is full fine-tuning worth it at a tiny label budget, or does it overfit?
- What does the deployed model's per-class behavior look like, and which defect class is still weak?

## Assumptions
- The legacy archive (source task) and the new line (target task) share visual primitives — blob/arm/speckle shapes on a metal plate — so lower-layer filters should transfer.
- Synthetic images stand in for real AOI (automated optical inspection) imagery; class archetypes are simplified but the data-poor structure is realistic.
- Label budget is fixed by the scenario: 40/class train, 30/class test, no active learning or extra labeling in scope.
- A single small CNN (48x48 grayscale) is the right model class; no pre-trained ImageNet weights are available or needed for the demonstration.
- Fixed seed 42 throughout; ties at this sample size are honest measurement noise, not a hidden ranking.

## Folder structure
```
project_15_defect_transfer_learning/
├── data/
│   ├── pretrain/               # source task: 3 classes x 300 (legacy line)
│   ├── solder/train/           # target task: 3 classes x 40
│   ├── solder/test/            # target task: 3 classes x 30
│   ├── models/                 # base.keras, solder_cnn.keras
│   └── DATA_DOCUMENTATION.md
├── src/
│   ├── generate_data.py        # procedural image generator (seed 42)
│   ├── transfer_learning.py    # backbone, configs, training pipeline
│   └── main.py
├── notebook/
│   └── defect_transfer_learning.ipynb
└── outputs/                    # charts (PNG)
```

## Install prerequisites
Python 3.11 with:
```
numpy, pandas, matplotlib, scikit-learn, pillow, tensorflow>=2.15
```
See `requirements.txt`.

## Run the Python program
```
cd project_15_defect_transfer_learning
python src/main.py
```
It pretrains the backbone on the legacy task, trains all four target configs, prints the comparison and the best model's classification report, saves `data/models/solder_cnn.keras`, and writes charts to `outputs/`.

## Run the notebook
```
cd notebook
jupyter notebook defect_transfer_learning.ipynb
```
The notebook reads `../data/` and reproduces the analysis interactively (no model training cells — it consumes the saved models and generated data).

## Optional: recreate the data
```
python src/generate_data.py
```
Regenerates both image sets with seed 42 (re-run `main.py` afterwards to rebuild models).

## Key observations (what the output means)
- The source task is easy: pretrained backbone reaches **0.917 validation accuracy** on 900 legacy images, confirming the backbone can encode the shared visual primitives.
- Target task results (120 labeled images, 96 fit / 24 validation; 90 test images, chance = 0.333): **scratch 0.700**, **scratch + augmentation 0.722**, **transfer frozen 0.767**, **transfer fine-tuned 0.767**.
- Transfer is the biggest single win (+0.067 over scratch); augmentation alone recovers barely half of that (+0.022). The legacy backbone's filters already know blob/arm/speckle shapes.
- **Fine-tuning buys nothing at this label budget** — it ties frozen (0.767) and its learning curve shows the validation accuracy drifting as 96 fit samples overfit late filters. Ship the frozen model: same accuracy, fewer trainable parameters, faster training.
- Best model (frozen): good f1 0.92, insufficient f1 0.74, **bridging f1 0.62** — clutter streaks mimic the bridging arm signature, so the thin-arm defect is the production weak spot.
- Decision guidance: freeze now, fine-tune when the label pool reaches hundreds per class; spend labeling effort on bridging images specifically.

## Improvements / next steps
- Label 100+ bridging examples first (targeted acquisition beats uniform labeling).
- Compare against ImageNet-pretrained backbones (MobileNetV2/V3 transfer) and test whether the source-task archive is still worth it once big public backbones are available.
- Replace synthetic classes with real AOI crops and domain-adversarial augmentation (lighting/angle shifts) to close the synthetic-to-real gap.
- Add confidence thresholds with human-in-the-loop routing for low-confidence bridging predictions, and track class-wise precision in production rather than overall accuracy.
