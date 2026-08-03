"""
webcam_demo.py
---------------
Part F (Bonus): real-time inference on webcam feed.
Displays LIVE (green) or SPOOF (red) with confidence overlaid on each frame.

Usage:
    python webcam_demo.py --model liveness_model.pth --threshold 0.62
Press 'q' to quit.
"""

import argparse
import time

import cv2
from PIL import Image

from liveness_infer import LivenessPredictor, INFER_TF
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="liveness_model.pth")
    ap.add_argument("--threshold", type=float, default=0.5,
                     help="Use the calibrated threshold from liveness_eval.py's eval_summary.json")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    predictor = LivenessPredictor(args.model, threshold=args.threshold)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try a different --camera index.")

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = INFER_TF(pil_img).unsqueeze(0).to(predictor.device)

        t0 = time.time()
        with torch.no_grad():
            probs = F.softmax(predictor.model(tensor), dim=1).squeeze(0).cpu()
        infer_ms = (time.time() - t0) * 1000

        live_prob = probs[predictor.live_idx].item()
        is_live = live_prob >= predictor.threshold
        label = "LIVE" if is_live else "SPOOF"
        icon = "OK" if is_live else "X"
        color = (0, 200, 0) if is_live else (0, 0, 220)  # BGR

        text = f"{icon} {label}  conf={max(live_prob, 1-live_prob):.2f}  {infer_ms:.0f}ms"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), color, -1)
        cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Liveness / PAD Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
