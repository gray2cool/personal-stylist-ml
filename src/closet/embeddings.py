"""
Part 1 -> Part 2/3 Bridge: CLIP Feature Embedding Engine

Uses Hugging Face's pre-trained OpenAI CLIP model (clip-vit-base-patch32)
to convert both clothing images and text style descriptions into normalized
512-dimensional vectors in the same shared embedding space.

Optimized to run smoothly on a local CPU for single items or small closets.
"""

from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# Standard lightweight CLIP model (~600MB download on first run, cached locally)
DEFAULT_MODEL_ID = "openai/clip-vit-base-patch32"


class CLIPEmbedder:
    """
    Wrapper around Hugging Face CLIP for generating normalized image and text embeddings.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cpu"):
        self.device = device
        self.model_id = model_id
        print(f"Loading CLIP model '{model_id}' on {device}...")

        try:
            self.processor = CLIPProcessor.from_pretrained(model_id)
            self.model = CLIPModel.from_pretrained(model_id).to(self.device)
            self.model.eval()  # Set to evaluation mode for inference
        except Exception as e:
            raise RuntimeError(
                f"Failed to load CLIP model '{model_id}'. "
                f"Check your internet connection for the initial download. Error: {e}"
            )

    def embed_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """
        Generates a normalized 512-dim embedding vector for a single garment image.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                # L2-normalize so cosine similarity becomes a simple dot product
                if not isinstance(image_features, torch.Tensor):
                     image_features = getattr(image_features, "image_embeds", image_features.pooler_output)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            return image_features.squeeze(0).cpu().numpy()
        except Exception as e:
            raise RuntimeError(f"Error embedding image '{image_path}': {e}")

    def embed_text(self, text_prompt: str) -> np.ndarray:
        """
        Generates a normalized 512-dim embedding vector for a style description
        (e.g., '90s minimalist streetwear', 'old money autumn sweater').
        """
        try:
            inputs = self.processor(
                text=[text_prompt],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)

            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                if not isinstance(text_features, torch.Tensor):
                    text_features = getattr(text_features, "text_embeds", text_features.pooler_output)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            return text_features.squeeze(0).cpu().numpy()
        except Exception as e:
            raise RuntimeError(f"Error embedding text '{text_prompt}': {e}")

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Computes cosine similarity between two 1D numpy vectors.
        Because our embeddings are already L2-normalized, this is just their dot product.
        Returns a score between -1.0 and 1.0 (higher = better match).
        """
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def search_closet_by_style(
        self,
        style_prompt: str,
        closet_embeddings: Dict[str, np.ndarray],
        top_k: int = 3,
    ) -> List[Dict[str, Union[str, float]]]:
        """
        Ranks all garments in a dictionary of {item_name: embedding} against a text style prompt.
        """
        style_vec = self.embed_text(style_prompt)
        scored_items = []

        for item_name, item_vec in closet_embeddings.items():
            score = self.cosine_similarity(style_vec, item_vec)
            scored_items.append({"item": item_name, "score": round(score, 4)})

        # Sort highest similarity first
        scored_items.sort(key=lambda x: x["score"], reverse=True)
        return scored_items[:top_k]


if __name__ == "__main__":
    # Quick local test using any cleaned images in data/processed/
    processed_dir = Path("data/processed")
    image_files = list(processed_dir.glob("*.jpg")) + list(processed_dir.glob("*.png"))

    if not image_files:
        print(
            "No cleaned images found in data/processed/. "
            "Run src/closet/preprocess.py first to populate your virtual closet!"
        )
    else:
        embedder = CLIPEmbedder(device="cpu")
        closet_vectors: Dict[str, np.ndarray] = {}

        print(f"\nEmbedding {len(image_files)} closet item(s)...")
        for img_path in image_files:
            closet_vectors[img_path.name] = embedder.embed_image(img_path)
            print(f"  - Embedded {img_path.name} -> shape {closet_vectors[img_path.name].shape}")

        # Test a sample style query
        test_prompt = "formal leather dress shoes"
        print(f"\nSearching closet for style: '{test_prompt}'")
        matches = embedder.search_closet_by_style(test_prompt, closet_vectors, top_k=3)
        for rank, match in enumerate(matches, start=1):
            print(f"  {rank}. {match['item']} (Similarity: {match['score']})")