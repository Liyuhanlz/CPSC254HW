#!/usr/bin/env python3
"""
predict_my_digits.py

Predict digit images using a CNN trained on MNIST (improved_digit_cnn.pth).
Automatically inverts and normalizes images to match MNIST style.

Usage:
  python predict_my_digits.py --model improved_digit_cnn.pth --images digit2.jpg digit4.jpg digit8.jpg
"""

import argparse
import os
from typing import List
from PIL import Image, ImageOps
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

from improved_digit_cnn import CNN


def image_to_mnist_tensor(path: str, device: torch.device, show=False):
    """
    Convert a photo of a handwritten digit into an MNIST-style tensor.
    NOTE: normalization matches training: transforms.Normalize((0.1307,), (0.3081,))
    """
    import cv2

    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    # 1) Load as grayscale (MNIST is single-channel; photos are usually RGB)
    gray = np.array(Image.open(path).convert("L"), dtype=np.uint8)

    # 2) MNIST digits are white on a black background. If the border of the
    #    image is bright (paper photo), invert it.
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if border.mean() > 127:
        gray = 255 - gray

    # 3) Denoise and stretch contrast to the full 0-255 range
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    # 4) Otsu threshold removes shadows / uneven paper lighting
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5) Crop to the digit's bounding box (largest blobs only, to ignore specks)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n > 1:
        max_area = stats[1:, cv2.CC_STAT_AREA].max()
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.1 * max_area]
        binary = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
    pts = cv2.findNonZero(binary)
    if pts is not None:
        x, y, w, h = cv2.boundingRect(pts)
        digit = binary[y:y + h, x:x + w]
    else:  # fallback: center crop
        h0, w0 = binary.shape
        side = min(h0, w0)
        digit = binary[(h0 - side) // 2:(h0 + side) // 2, (w0 - side) // 2:(w0 + side) // 2]

    # 6) Like MNIST: fit the digit into a 20x20 box (keep aspect ratio),
    #    place it in a 28x28 canvas and center it by center of mass
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    digit = cv2.resize(digit, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x0, y0 = (28 - nw) // 2, (28 - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = digit
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        M = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
        canvas = cv2.warpAffine(canvas, M, (28, 28))

    if show:
        import matplotlib.pyplot as plt
        plt.imshow(canvas, cmap="gray")
        plt.title(os.path.basename(path))
        plt.axis("off")
        plt.show()

    # 7) Scale to [0,1] and apply the same normalization used in training
    arr = canvas.astype(np.float32) / 255.0
    arr = (arr - 0.1307) / 0.3081
    return torch.from_numpy(arr).view(1, 1, 28, 28).to(device)


def load_trained_model(model_path: str, device: torch.device):
    """
    Load state_dict into CNN. Uses non-strict load and prints a warning if any keys differ.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = CNN().to(device)
    state = torch.load(model_path, map_location=device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        print(f"Warning: strict load failed ({e}); retrying with strict=False")
        model.load_state_dict(state, strict=False)
    model.eval()
    return model


def predict_images(model_path: str, image_paths: List[str], device_str: str = "cpu", show=False):
    device = torch.device(device_str)

    model = load_trained_model(model_path, device)
    results = []
    with torch.no_grad():
        for p in image_paths:
            x = image_to_mnist_tensor(p, device, show=show)
            probs = F.softmax(model(x), dim=1)[0]  # model outputs log-probs; softmax gives probs
            conf, pred = probs.max(dim=0)
            results.append(f"Prediction for {os.path.basename(p)}: {pred.item()} (conf={conf.item():.4f})")
    return results


def main():
    parser = argparse.ArgumentParser(description="Predict digit images using improved_digit_cnn.pth.")
    parser.add_argument("--model", type=str, default="improved_digit_cnn.pth", help="Path to model file")
    parser.add_argument(
        "--images",
        nargs="*",
        default=["../datasets/digits/digit2.jpg", "../datasets/digits/digit4.jpg", "../datasets/digits/digit6.jpg", "../datasets/digits/digit8.jpg"],
        help="Image files to predict",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on (cpu or cuda)")
    parser.add_argument("--show", action="store_true", help="Show preprocessed images for debugging")
    args = parser.parse_args()

    lines = predict_images(args.model, args.images, args.device, show=args.show)
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
