# Data Documentation

## 1. What data is being used?
Two synthetic grayscale image sets (48x48 PNGs), both from the same fictional electronics factory:

- **Source task (`data/pretrain/`)** — 900 images of solder joints on a **legacy product line**, 3 classes x 300: `wafer_excess`, `wafer_normal`, `wafer_thin`. Many labels, strong visual signal. Used only to pretrain the CNN backbone.
- **Target task (`data/solder/`)** — the product line we actually care about, deliberately data-poor: `train/` 40 images per class, `test/` 30 per class (210 images) for classes `bridging`, `good`, `insufficient` (folder order is alphabetical, so class index 0 = bridging).

All images share the same visual primitives: a bright blob (solder volume), an arm/streak extending from it, scattered speckle, on a noisy metal plate background.

## 2. Why was this data selected?
The real-world version of this problem is a new product line with almost no labeled images, while the factory's archive holds thousands of labeled images from an older line. This dataset reproduces exactly that situation: a large, easy source task and a tiny, harder target task built from the same visual elements, so transfer learning can be tested honestly. The target task is made genuinely hard on purpose (clutter streaks on every image, weak class signal, 40 labels per class) so the recipes (scratch, augmentation, frozen transfer, fine-tuning) separate measurably instead of all scoring ~99%.

## 3. How was the data obtained?
Generated entirely by `src/generate_data.py` (seed 42): procedural drawing of plates, blobs, arms, rings, speckle, and clutter streaks, saved as 8-bit grayscale PNGs. No external or real-world images were used.

## 4. Where is the data located and how often is it refreshed?
- `data/pretrain/<class>/*.png` (3 x 300)
- `data/solder/train/<class>/*.png` (3 x 40)
- `data/solder/test/<class>/*.png` (3 x 30)
- `data/models/base.keras` (pretrained backbone) and `data/models/solder_cnn.keras` (deployed target model) — artifacts, not raw data.

Static: regenerate with `python src/generate_data.py` (same seed reproduces every pixel). In production, the archive would refresh with every inspection shift and the labeled target pool would grow as engineers label rejects.

## 5. What does the data look like? (schema / data dictionary)
| Field | Type | Description |
|---|---|---|
| image | 48x48 uint8 grayscale PNG | solder joint close-up, 0-255 intensity |
| folder name | string | class label (directory per class) |
| pretrain classes | enum | wafer_excess (blob + long arm), wafer_normal (blob + ring), wafer_thin (small blob + speckle) |
| solder classes | enum | good (large blob + ring), bridging (blob + broken thin arm), insufficient (small blob + speckle) |
| train/test split | directory | fixed by folder; pretrain split is 80/20 random (seed 42) inside training code |

Pretrain and solder class names are paired by construction (excess~bridging via arm, thin~insufficient via speckle, normal~good via blob+ring) — that pairing is the transfer bridge.

## 6. What are the known issues in the data?
- Class definitions are synthetic archetypes, not the full defect taxonomy a real AOI system produces (no tilted parts, voids, or multi-defect images).
- Target images contain clutter streaks that mimic the class arm signature — the hard case `bridging` (f1 0.62) is exactly where clutter confuses the model.
- 40 labeled images per class is below what real fine-tuning practice recommends; results at this budget are high-variance, and ties (frozen vs fine-tuned at 0.767) should not be over-read.
- Source and target tasks share visual primitives by design; a real archive transfer is usually messier (different cameras, lighting, substrates), so the gain here is a best-case framing.

## 7. How was the data altered for analysis?
No pixel alterations were written to disk. At load time images are normalized to float32 [0,1] and given a channel dimension (N,48,48,1). Training adds online augmentation (rotation 25°, shifts 15%, zoom 20%, horizontal flip) only for the `scratch_aug` config. Class labels come from folder names; images are never resized or cropped.

## 8. Privacy / compliance
Fully synthetic; contains no personal data and no real factory imagery. Safe to publish and share.
