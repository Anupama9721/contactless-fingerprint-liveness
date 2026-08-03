"""
liveness_infer.py
------------------
Inference: takes an image path -> returns LIVE/SPOOF + confidence.

Loads the checkpoint saved by liveness_train.py (which stores the
backbone name and class_to_idx mapping alongside the weights, so this
script doesn't need to guess either).

Usage (single image):
    python liveness_infer.py --image path/to/finger.jpg --model liveness_model.pth

Usage (as a module):
    from liveness_infer import LivenessPredictor
    predictor = LivenessPredictor("liveness_model.pth")
    result = predictor.predict("finger.jpg")
    # {"label": "LIVE", "confidence": 0.93, "live_prob": 0.93,
    #  "spoof_prob": 0.07, "inference_ms": 42.1}
"""

import argparse
import time

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from liveness_train import build_model, IMG_SIZE

DEFAULT_THRESHOLD = 0.5  # overridden by liveness_eval.py's calibrated value in production

INFER_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class LivenessPredictor:
    def __init__(self, model_path: str, threshold: float = DEFAULT_THRESHOLD, device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(model_path, map_location=self.device)

        self.class_to_idx = checkpoint["class_to_idx"]  # e.g. {'live': 0, 'spoof': 1}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.live_idx = self.class_to_idx["live"]

        self.model = build_model(checkpoint["backbone"], pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.threshold = threshold

    def predict(self, image_path: str) -> dict:
        img = Image.open(image_path).convert("RGB")
        tensor = INFER_TF(img).unsqueeze(0).to(self.device)

        t0 = time.time()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu()
        inference_ms = (time.time() - t0) * 1000

        live_prob = probs[self.live_idx].item()
        spoof_prob = 1.0 - live_prob
        label = "LIVE" if live_prob >= self.threshold else "SPOOF"

        return {
            "label": label,
            "confidence": max(live_prob, spoof_prob),
            "live_prob": live_prob,
            "spoof_prob": spoof_prob,
            "threshold_used": self.threshold,
            "inference_ms": inference_ms,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="liveness_model.pth")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                     help="Calibrated threshold from liveness_eval.py (default 0.5 is NOT the calibrated value)")
    args = ap.parse_args()

    predictor = LivenessPredictor(args.model, threshold=args.threshold)
    result = predictor.predict(args.image)

    icon = "✅" if result["label"] == "LIVE" else "❌"
    print(f"{icon} {result['label']}  (confidence={result['confidence']:.3f}, "
          f"live_prob={result['live_prob']:.3f}, threshold={result['threshold_used']:.2f})")
    print(f"Inference time: {result['inference_ms']:.1f} ms")


if __name__ == "__main__":
    main()
