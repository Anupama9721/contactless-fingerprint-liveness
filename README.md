# Fingerprint Liveness Detection (PAD Module)

Assignment 3 — YellowSense Technologies contactless fingerprint challenge.

Binary classifier (transfer learning on MobileNetV3-Small) that decides
whether a captured fingerprint image is from a real, live finger or a
spoof (printed photo / screen replay).

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Collect data

Pick **Option A** (fastest, no downloads):

```
data/
├── live/    <- 30 photos of your own fingertip (vary angle, lighting, distance)
└── spoof/   <- 30 photos: print a photo of the finger and re-photograph it,
               plus a few of a phone screen showing a finger photo, re-photographed
```

Or **Option B**: download [SOCOFing](https://kaggle.com/datasets/ruizgara/socofing)
from Kaggle as your `live/` set, and print+re-photograph 30 of those images
for `spoof/`. See the assignment PDF for full details — don't use LivDet
(access-gated).

## 3. Prepare the dataset (resize + 70/15/15 split)

```bash
python data_prep.py --raw_dir data --out_dir data
```

Produces `data/train`, `data/val`, `data/test`, each with `live/` and `spoof/`
subfolders, all images resized to 224×224.

## 4. Train

```bash
python liveness_train.py --data_dir data --epochs 20 --lr 0.001 \
    --backbone mobilenet_v3_small --out liveness_model.pth
```

Swap `--backbone` for `efficientnet_b0` or `resnet18` if you want to compare
backbones for the report.

## 5. Calibrate threshold + evaluate

```bash
python liveness_eval.py --data_dir data --model liveness_model.pth --target_bpcer 0.03
```

This:
- Sweeps threshold 0.00 → 1.00 on the **validation** set.
- Picks the threshold where BPCER ≈ 3% (we fix user inconvenience, then read
  off the resulting security level — see report question 6).
- Reports APCER at that threshold and the EER (APCER = BPCER point).
- Re-scores the held-out **test** set at that calibrated threshold for the
  final numbers.
- Saves `score_distribution.png`, `apcer_bpcer_curve.png`, `eval_summary.json`.

Use the numbers in `eval_summary.json` to fill in `report.pdf` (see
`report_template.md` — answer the 7 questions from the assignment, then
export to PDF).

## 6. Run inference on a single image

```bash
python liveness_infer.py --image path/to/finger.jpg --model liveness_model.pth \
    --threshold 0.62   # use the calibrated value from eval_summary.json
```

## 7. Bonus: real-time webcam demo

```bash
python webcam_demo.py --model liveness_model.pth --threshold 0.62
```

## File map (matches assignment deliverables table)

| File | Description |
|---|---|
| `data_prep.py` | Splits/resizes raw images into train/val/test |
| `liveness_train.py` | Training script |
| `liveness_infer.py` | Inference: image path → LIVE/SPOOF + confidence |
| `liveness_eval.py` | Evaluation + plots (APCER, BPCER, EER, histograms) |
| `webcam_demo.py` | Bonus real-time webcam inference |
| `liveness_model.pth` | Trained model weights (produced by training) |
| `score_distribution.png` | Histogram plot (produced by eval) |
| `apcer_bpcer_curve.png` | Tradeoff curve (produced by eval) |
| `eval_summary.json` | Raw numbers for the report |
| `report_template.md` | Skeleton for `report.pdf` — fill in and export |

## Notes on design choices

- **Backbone**: MobileNetV3-Small — small enough for the "<500ms CPU
  inference" target, pretrained on ImageNet so it transfers reasonably well
  even from a small (30–60 image) dataset.
- **Why fix BPCER, not APCER**: BPCER is a UX cost we control (how often we
  annoy real users); APCER is the security cost. Assignment spec: fix
  BPCER ≤ 3%, then report whatever APCER results — that tells you the actual
  security level at an acceptable UX cost.
- **Class index mapping**: `ImageFolder` assigns indices alphabetically, so
  `live=0, spoof=1` automatically — the checkpoint stores this mapping
  explicitly anyway so nothing downstream has to assume it.
- With only ~30 images per class this is a proof-of-concept, not a
  production-grade PAD system — see report question 7 for what a 3-month,
  properly-resourced version would look like.
