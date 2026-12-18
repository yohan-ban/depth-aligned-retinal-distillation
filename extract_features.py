"""Extract a pooled student representation from a trusted training checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.transform import get_test_transform
from model.dune import load_student_encoder_from_checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("features.npy"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    encoder, step = load_student_encoder_from_checkpoint(args.checkpoint)
    encoder = encoder.to(args.device).eval()
    with Image.open(args.image) as image:
        x = get_test_transform(224)(image.convert("RGB"))
    patches = encoder(x.unsqueeze(0).to(args.device))["x_norm_patchtokens"]
    features = patches.mean(dim=1).float().cpu().numpy()
    np.save(args.output, features)
    print(f"Step {step} | feature shape {features.shape} | saved to {args.output}")


if __name__ == "__main__":
    main()
