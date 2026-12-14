"""MobileNetV2 image classification with Grad-CAM visualization."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions,
)
from tensorflow.keras.preprocessing import image

tf.get_logger().setLevel("ERROR")

# Preserve the original pretrained classifier.
model = MobileNetV2(weights="imagenet")

# Expose the final spatial feature maps for Grad-CAM.
feature_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=model.get_layer("out_relu").output,
)

def make_gradcam(batch, class_index):
    """Calculate class-specific gradient-weighted activation."""

    head = model.get_layer("predictions")

    # Use the original classification head's pre-softmax score.
    with tf.GradientTape() as tape:
        features = feature_model(batch, training=False)
        tape.watch(features)

        pooled = tf.reduce_mean(features, axis=(1, 2))
        logits = tf.matmul(pooled, head.kernel) + head.bias
        score = logits[:, class_index]

    gradients = tape.gradient(score, features)

    if gradients is None:
        raise RuntimeError("Grad-CAM gradients unavailable.")

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))

    heatmap = tf.reduce_sum(
        features[0] * weights,
        axis=-1,
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap),
    ).numpy()

    if not np.isfinite(heatmap).all():
        raise RuntimeError("Invalid heatmap values.")

    if float(heatmap.max()) <= 0:
        raise RuntimeError("No positive class activation.")

    return heatmap

def save_gradcam(path, heatmap):
    """Generate full-resolution heatmap and overlay."""

    original = Image.open(path).convert("RGB")
    rgb = np.asarray(original)

    height, width = rgb.shape[:2]

    resized = cv2.resize(
        heatmap,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    resized = np.clip(resized, 0, 1)

    colors = cv2.applyColorMap(
        np.uint8(resized * 255),
        cv2.COLORMAP_JET,
    )

    colors = cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)

    # Preserve visibility of the source image in weak regions.
    alpha = (0.55 * resized)[..., None]

    overlay = np.clip(
        rgb * (1 - alpha) + colors * alpha,
        0,
        255,
    ).astype(np.uint8)

    path = Path(path)

    heatmap_path = path.with_name(
        path.stem + "_heatmap.png"
    )

    overlay_path = path.with_name(
        path.stem + "_gradcam.png"
    )

    Image.fromarray(colors).save(heatmap_path)
    Image.fromarray(overlay).save(overlay_path)

    print("Heatmap:", heatmap_path)
    print("Overlay:", overlay_path)
    print("Activation grid:", heatmap.shape)

    row, col = np.unravel_index(
        np.argmax(heatmap), heatmap.shape
    )

    print(
        "Peak activation location:",
        f"x={(col + 0.5) / heatmap.shape[1]:.3f}",
        f"y={(row + 0.5) / heatmap.shape[0]:.3f}",
    )

    # Quantify spatial regions rather than guessing object names.
    regions = []

    rows = np.array_split(resized, 3, axis=0)

    for r, block in enumerate(rows):
        for c, region in enumerate(
            np.array_split(block, 3, axis=1)
        ):
            vertical = ["top", "middle", "bottom"][r]
            horizontal = ["left", "center", "right"][c]

            regions.append(
                (float(region.mean()),
                 f"{vertical}-{horizontal}")
            )

    print("Strongest regional activations:")

    for value, name in sorted(
        regions, reverse=True
    )[:3]:
        print(f"  {name}: {value:.4f}")

def classify_image(image_path):
    """Classify an image using the starter's preprocessing."""

    img = image.load_img(
        image_path, target_size=(224, 224)
    )

    batch = np.expand_dims(
        preprocess_input(image.img_to_array(img)),
        axis=0,
    )

    predictions = model.predict(batch, verbose=0)

    print("Top-3 predictions:", image_path)

    for _, label, confidence in decode_predictions(
        predictions, top=3
    )[0]:
        print(f"  {label}: {confidence:.6f}")

    class_index = int(np.argmax(predictions[0]))

    heatmap = make_gradcam(batch, class_index)
    save_gradcam(image_path, heatmap)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?")
    args = parser.parse_args()

    if args.image:
        classify_image(args.image)
    else:
        while True:
            path = input("Enter image filename: ").strip()

            if path.lower() == "exit":
                break

            try:
                classify_image(path)
            except Exception as exc:
                print("Error:", exc)
