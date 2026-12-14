"""Cinematic Sapphire: luminance-aware artistic color grading."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

def apply_sapphire(image_path, output_path, strength):
    """Preserve composition while grading light and color."""

    if not 0 <= strength <= 1:
        raise ValueError("Strength must be between 0 and 1.")

    original = Image.open(image_path).convert("RGB")

    rgb = np.asarray(
        original, dtype=np.float32
    ) / 255.0

    # Approximate perceptual luminance in encoded RGB.
    luminance = np.sum(
        rgb * np.array([0.2126, 0.7152, 0.0722]),
        axis=2,
        keepdims=True,
    )

    shadows = np.clip(
        (0.55 - luminance) / 0.55, 0, 1
    )

    warmth = np.clip(
        rgb[..., 0:1] - rgb[..., 2:3], 0, 1
    )

    # Protect highlights from excessive color grading.
    protection = 1 - np.clip(
        (luminance - 0.75) / 0.25, 0, 1
    )

    cool_grade = np.array(
        [-0.025, 0.008, 0.075]
    )

    warm_grade = np.array(
        [0.045, 0.014, -0.015]
    )

    graded = rgb + strength * protection * (
        shadows * cool_grade
        + warmth * warm_grade
    )

    # Controlled saturation increase.
    graded += (
        graded - luminance
    ) * 0.10 * strength * protection

    # Moderate midtone contrast, retaining extreme values.
    contrast = (
        (luminance - 0.5)
        * luminance
        * (1 - luminance)
    )

    graded += contrast * 0.20 * strength

    result = Image.fromarray(
        np.uint8(np.clip(graded, 0, 1) * 255)
    )

    # Subtle detail enhancement without resizing.
    sharpened = result.filter(
        ImageFilter.UnsharpMask(
            radius=1.4,
            percent=55,
            threshold=4,
        )
    )

    result = Image.blend(
        result, sharpened, strength * 0.35
    )

    result.save(output_path)

    output = np.asarray(result, dtype=np.float32)

    difference = np.abs(output - rgb * 255)

    print("Input:", image_path)
    print("Output:", output_path)
    print("Strength:", strength)
    print("Dimensions:", result.size)
    print("Dimensions preserved:",
          result.size == original.size)
    print("Mean absolute RGB change:",
          round(float(difference.mean()), 4))

    before_clip = np.mean(
        np.any(rgb >= 1.0, axis=2)
    ) * 100

    after_clip = np.mean(
        np.any(output >= 255, axis=2)
    ) * 100

    print("Pixels with saturated channels (%):",
          round(float(before_clip), 4),
          "->", round(float(after_clip), 4))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("image")
    parser.add_argument("output")
    parser.add_argument(
        "--strength", type=float, default=0.65
    )

    args = parser.parse_args()

    apply_sapphire(
        args.image,
        args.output,
        args.strength,
    )
