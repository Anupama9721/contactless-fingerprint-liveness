"""
liveness_eval.py
-----------------
Part C (Threshold Calibration) + Part D (Evaluation Metrics) + Part E
(Required Plots) for the Liveness / PAD assignment.

Steps:
1. Run inference on the validation set to get a live-probability score
   per image.
2. Sweep threshold 0.0 -> 1.0 in steps of 0.01. At each threshold,
   compute:
       BPCER = fraction of LIVE images scored below threshold (real
               users wrongly rejected)
       APCER = fraction of SPOOF images scored at/above threshold
               (spoof attacks wrongly accepted)
3. Pick the threshold where BPCER is closest to (but not exceeding)
   3% -- we fix BPCER, not APCER, because BPCER is a user-inconvenience
   cost we control, while APCER is the security metric we want to
   minimize AT that fixed inconvenience level.
4. Report APCER at that threshold, plus the EER (threshold where
   APCER == BPCER).
5. Re-run the whole thing on the held-out test set using the
   calibrated threshold, and report final APCER/BPCER/EER/inference
   time there -- this is the number that goes in report.pdf.
6. Save score_distribution.png and apcer_bpcer_curve.png.

Usage:
    python liveness_eval.py --data_dir data --model liveness_model.pth
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from liveness_infer import LivenessPredictor, INFER_TF
import torch
import torch.nn.functional as F
from PIL import Image

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_scores(predictor: LivenessPredictor, split_dir: Path):
    """Returns (live_scores, spoof_scores, avg_inference_ms).
    live_scores / spoof_scores are the model's P(live) for each image."""
    live_scores, spoof_scores, times = [], [], []

    for cls, bucket in [("live", live_scores), ("spoof", spoof_scores)]:
        folder = split_dir / cls
        files = [p for p in folder.iterdir() if p.suffix.lower() in VALID_EXT]
        for f in files:
            img = Image.open(f).convert("RGB")
            tensor = INFER_TF(img).unsqueeze(0).to(predictor.device)
            t0 = time.time()
            with torch.no_grad():
                logits = predictor.model(tensor)
                probs = F.softmax(logits, dim=1).squeeze(0).cpu()
            times.append((time.time() - t0) * 1000)
            bucket.append(probs[predictor.live_idx].item())

    avg_ms = float(np.mean(times)) if times else 0.0
    return np.array(live_scores), np.array(spoof_scores), avg_ms


def sweep_thresholds(live_scores, spoof_scores, step: float = 0.01):
    """Returns arrays: thresholds, bpcer, apcer."""
    thresholds = np.arange(0.0, 1.0 + step, step)
    bpcer = np.array([(live_scores < t).mean() for t in thresholds])   # real users rejected
    apcer = np.array([(spoof_scores >= t).mean() for t in thresholds])  # spoofs accepted
    return thresholds, bpcer, apcer


def find_bpcer_operating_point(thresholds, bpcer, apcer, target_bpcer=0.03):
    """Finds the threshold where BPCER is closest to target without
    exceeding it (i.e. we don't reject more real users than we budgeted for).
    Falls back to the closest overall match if none stay under budget."""
    under_budget = np.where(bpcer <= target_bpcer)[0]
    if len(under_budget) > 0:
        # among those under budget, take the one with BPCER closest to target
        # (highest BPCER <= target -> generally lowest APCER)
        idx = under_budget[np.argmax(bpcer[under_budget])]
    else:
        idx = np.argmin(np.abs(bpcer - target_bpcer))
    return thresholds[idx], bpcer[idx], apcer[idx]


def find_eer(thresholds, bpcer, apcer):
    """EER = point where APCER == BPCER (curves cross)."""
    diff = np.abs(apcer - bpcer)
    idx = np.argmin(diff)
    eer = (apcer[idx] + bpcer[idx]) / 2.0
    return thresholds[idx], eer


def plot_score_distribution(live_scores, spoof_scores, threshold, out_path):
    plt.figure(figsize=(8, 5))
    bins = np.linspace(0, 1, 30)
    plt.hist(live_scores, bins=bins, alpha=0.6, color="green", label="LIVE")
    plt.hist(spoof_scores, bins=bins, alpha=0.6, color="red", label="SPOOF")
    plt.axvline(threshold, color="black", linestyle="--", label=f"threshold={threshold:.2f}")
    plt.xlabel("P(live) score")
    plt.ylabel("Count")
    plt.title("Genuine (LIVE) vs Spoof Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_apcer_bpcer_tradeoff(bpcer, apcer, eer_point, out_path):
    plt.figure(figsize=(8, 5))
    order = np.argsort(bpcer)
    plt.plot(bpcer[order] * 100, apcer[order] * 100, color="steelblue")
    plt.scatter([eer_point[0] * 100], [eer_point[1] * 100], color="black", zorder=5,
                label=f"EER ~ {eer_point[1]*100:.1f}%")
    plt.xlabel("BPCER (%) -- real users rejected")
    plt.ylabel("APCER (%) -- spoofs accepted")
    plt.title("APCER vs BPCER Tradeoff")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="liveness_model.pth")
    ap.add_argument("--target_bpcer", type=float, default=0.03)
    args = ap.parse_args()

    predictor = LivenessPredictor(args.model)  # threshold set later
    data_dir = Path(args.data_dir)

    # --- Step 1-4: calibrate on validation set ---
    print("Scoring validation set...")
    val_live, val_spoof, _ = collect_scores(predictor, data_dir / "val")
    thresholds, bpcer, apcer = sweep_thresholds(val_live, val_spoof)
    op_threshold, op_bpcer, op_apcer = find_bpcer_operating_point(
        thresholds, bpcer, apcer, args.target_bpcer)
    eer_threshold, eer_value = find_eer(thresholds, bpcer, apcer)

    print(f"\n=== Validation Calibration ===")
    print(f"Operating threshold (BPCER<={args.target_bpcer*100:.0f}%): {op_threshold:.2f}")
    print(f"  -> BPCER = {op_bpcer*100:.2f}%  |  APCER = {op_apcer*100:.2f}%")
    print(f"EER threshold: {eer_threshold:.2f}  |  EER = {eer_value*100:.2f}%")

    # --- Step 5: final evaluation on held-out test set at calibrated threshold ---
    print("\nScoring test set...")
    test_live, test_spoof, avg_ms = collect_scores(predictor, data_dir / "test")
    test_bpcer = (test_live < op_threshold).mean()
    test_apcer = (test_spoof >= op_threshold).mean()

    print(f"\n=== Final Test Set Results (threshold={op_threshold:.2f}) ===")
    print(f"BPCER: {test_bpcer*100:.2f}%")
    print(f"APCER: {test_apcer*100:.2f}%")
    print(f"Avg inference time: {avg_ms:.1f} ms (target < 500ms)")

    # --- Step 6: plots (built from validation scores, per Part E) ---
    plot_score_distribution(val_live, val_spoof, op_threshold, "score_distribution.png")
    plot_apcer_bpcer_tradeoff(bpcer, apcer, (eer_threshold, eer_value), "apcer_bpcer_curve.png")
    print("\nSaved plots: score_distribution.png, apcer_bpcer_curve.png")

    # Save a machine-readable summary too, useful for writing report.pdf
    summary = {
        "val_n_live": len(val_live),
        "val_n_spoof": len(val_spoof),
        "operating_threshold": float(op_threshold),
        "val_bpcer_at_operating_threshold": float(op_bpcer),
        "val_apcer_at_operating_threshold": float(op_apcer),
        "eer_threshold": float(eer_threshold),
        "eer_value": float(eer_value),
        "test_n_live": len(test_live),
        "test_n_spoof": len(test_spoof),
        "test_bpcer": float(test_bpcer),
        "test_apcer": float(test_apcer),
        "avg_inference_ms": avg_ms,
    }
    with open("eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved eval_summary.json (use these numbers in report.pdf)")


if __name__ == "__main__":
    main()
