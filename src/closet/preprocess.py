"""
Part 1: Virtual Closet Engine - Image Preprocessing Module

This script removes messy backgrounds from clothing photos, resizes them
to a standard 224x224 format for our neural networks (MobileNetV3/ResNet/CLIP),
and uses K-Means clustering to extract the dominant RGB color of the garment.
"""

import os
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from rembg import remove
from sklearn.cluster import KMeans


def remove_background_and_resize(
    input_path: str,
    output_path: str,
    target_size: Tuple[int, int] = (224, 224),
) -> Image.Image:
    """
    Loads a clothing image, strips the background using U-2-Net (via rembg),
    composites it onto a clean white background, and resizes it.
    """
    try:
        # 1. Open original image
        original_img = Image.open(input_path).convert("RGBA")

        # 2. Remove background (returns an RGBA image with transparent background)
        isolated_img = remove(original_img)

        # 3. Create a solid white background canvas and paste the garment on it
        white_bg = Image.new("RGBA", isolated_img.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, isolated_img).convert("RGB")

        # 4. Resize to standard ML input dimensions (224x224)
        resized_img = composited.resize(target_size, Image.Resampling.LANCZOS)

        # 5. Ensure output directory exists and save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        resized_img.save(output_path)

        return resized_img

    except Exception as e:
        raise RuntimeError(f"Failed to process image {input_path}: {e}")


def extract_dominant_color(image: Image.Image, n_clusters: int = 3) -> Tuple[int, int, int]:
    """
    Uses K-Means clustering on non-white pixels to find the dominant RGB color
    of the garment.
    """
    # Convert image to a flat list of RGB pixels
    img_array = np.array(image)
    pixels = img_array.reshape(-1, 3)

    # Filter out pure/near-white background pixels so they don't skew the color
    non_white_mask = np.any(pixels < 240, axis=1)
    garment_pixels = pixels[non_white_mask]

    if len(garment_pixels) == 0:
        return (255, 255, 255)  # Fallback if image is completely white

    # Run K-Means to group pixel colors into clusters
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(garment_pixels)

    # Find the cluster with the most pixels (the dominant garment color)
    counts = np.bincount(kmeans.labels_)
    dominant_cluster_idx = np.argmax(counts)
    dominant_rgb = kmeans.cluster_centers_[dominant_cluster_idx]

    return tuple(int(c) for c in dominant_rgb)


if __name__ == "__main__":
    # Quick local test: place a photo of a shirt at data/raw/sample_shirt.jpg
    sample_input = Path("data/raw/sample_shirt.jpg")
    sample_output = Path("data/processed/sample_shirt_clean.jpg")

    if sample_input.exists():
        print(f"Processing {sample_input}...")
        clean_img = remove_background_and_resize(str(sample_input), str(sample_output))
        dom_color = extract_dominant_color(clean_img)
        print(f"Success! Saved cleaned image to {sample_output}")
        print(f"Detected Dominant RGB Color: {dom_color}")
    else:
        print(
            f"No sample image found at {sample_input}. "
            "Drop a photo of a garment there and re-run this script!"
        )