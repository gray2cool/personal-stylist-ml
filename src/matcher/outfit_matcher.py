"""
Part 3: Wardrobe-to-Style Matching Engine

Combines CLIP cosine similarity (from Parts 1 & 2) with HSV color harmony rules
and outfit-composition constraints to recommend complete outfits from the user's
virtual closet that mimic a target modern-day aesthetic.
"""

import colorsys
import json
import sys
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure we can import CLIPEmbedder from src/closet/embeddings.py
sys.path.append(str(Path(__file__).resolve().parents[1]))
from closet.embeddings import CLIPEmbedder


def rgb_to_hsv_deg(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """
    Converts an (R, G, B) tuple in [0..255] to HSV with Hue in [0..360] degrees,
    and Saturation/Value in [0..1].
    """
    r, g, b = [c / 255.0 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360.0, s, v


def is_neutral(rgb: Tuple[int, int, int]) -> bool:
    """
    Determines if a color is a neutral (black, white, grey, or very low-saturation beige/navy).
    Neutrals pair harmoniously with almost anything.
    """
    _, s, v = rgb_to_hsv_deg(rgb)
    return s < 0.18 or v < 0.18 or v > 0.92


def color_harmony_score(rgb_a: Tuple[int, int, int], rgb_b: Tuple[int, int, int]) -> float:
    """
    Scores how well two garment colors pair together on a scale of [0.0, 1.0]
    using classic HSV color theory rules:
      - Neutral + Anything: 0.95
      - Monochromatic (hue diff <= 20°): 0.90
      - Analogous (hue diff <= 45°): 0.85
      - Complementary (hue diff near 180°): 0.80
      - Otherwise (neutral/experimental clash): 0.55
    """
    if is_neutral(rgb_a) or is_neutral(rgb_b):
        return 0.95

    h1, _, _ = rgb_to_hsv_deg(rgb_a)
    h2, _, _ = rgb_to_hsv_deg(rgb_b)
    diff = abs(h1 - h2)
    hue_dist = min(diff, 360.0 - diff)

    if hue_dist <= 20.0:
        return 0.90  # Monochromatic
    if hue_dist <= 45.0:
        return 0.85  # Analogous
    if 150.0 <= hue_dist <= 210.0:
        return 0.80  # Complementary
    return 0.55


class OutfitMatcher:
    """
    Loads style centroids from Part 2 (`data/trends_db.json`) and matches them
    against a user's virtual closet items to generate ranked outfit recommendations.
    """

    def __init__(self, trends_db_path: str = "data/trends_db.json"):
        self.trends_db_path = Path(trends_db_path)
        self.style_centroids: Dict[str, np.ndarray] = self._load_trends_db()

    def _load_trends_db(self) -> Dict[str, np.ndarray]:
        """
        Loads saved style centroids from Part 2's JSON database.
        """
        if not self.trends_db_path.exists():
            print(
                f"Warning: {self.trends_db_path} not found. "
                "Run `python src/trends/style_ingestor.py` first to generate style centroids."
            )
            return {}

        try:
            with open(self.trends_db_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                name: np.array(vec, dtype=np.float32)
                for name, vec in data.get("centroids", {}).items()
            }
        except Exception as e:
            raise RuntimeError(f"Failed to load trends DB from {self.trends_db_path}: {e}")

    def score_outfit(
        self,
        outfit_items: List[Dict],
        target_style_vec: np.ndarray,
        style_weight: float = 0.65,
        color_weight: float = 0.35,
    ) -> Dict:
        """
        Scores a single outfit combination (e.g. [top, bottom, shoes]) by combining:
          1. Average CLIP cosine similarity of each piece to the target style vector.
          2. Average pairwise HSV color harmony across all pieces in the outfit.
        """
        # 1. Semantic style similarity
        sim_scores = [
            CLIPEmbedder.cosine_similarity(item["embedding"], target_style_vec)
            for item in outfit_items
        ]
        avg_style_sim = float(np.mean(sim_scores)) if sim_scores else 0.0

        # 2. Pairwise color harmony
        harmony_scores = []
        for i in range(len(outfit_items)):
            for j in range(i + 1, len(outfit_items)):
                harmony_scores.append(
                    color_harmony_score(outfit_items[i]["rgb"], outfit_items[j]["rgb"])
                )
        avg_harmony = float(np.mean(harmony_scores)) if harmony_scores else 1.0

        # Weighted final score
        total_score = (style_weight * avg_style_sim) + (color_weight * avg_harmony)

        return {
            "items": [item["name"] for item in outfit_items],
            "style_similarity": round(avg_style_sim, 4),
            "color_harmony": round(avg_harmony, 4),
            "total_score": round(total_score, 4),
        }

    def recommend_outfits(
        self,
        closet_items: List[Dict],
        target_aesthetic: str,
        top_k: int = 3,
    ) -> List[Dict]:
        """
        Generates valid (top + bottom + shoes) outfit combinations from the user's
        closet and returns the top_k highest-scoring outfits for the target aesthetic.

        Each item dict in `closet_items` should contain:
          - 'name': str
          - 'category': str ('top', 'bottom', or 'shoes')
          - 'rgb': Tuple[int, int, int]
          - 'embedding': np.ndarray (512-dim normalized CLIP vector)
        """
        if target_aesthetic not in self.style_centroids:
            available = list(self.style_centroids.keys())
            raise ValueError(
                f"Aesthetic '{target_aesthetic}' not found. Available styles: {available}"
            )

        target_vec = self.style_centroids[target_aesthetic]

        tops = [item for item in closet_items if item["category"] == "top"]
        bottoms = [item for item in closet_items if item["category"] == "bottom"]
        shoes = [item for item in closet_items if item["category"] == "shoes"]

        if not (tops and bottoms and shoes):
            raise ValueError(
                "Closet must contain at least one 'top', one 'bottom', and one 'shoes' item."
            )

        # Evaluate every valid (top, bottom, shoes) combination
        scored_outfits = [
            self.score_outfit([t, b, s], target_vec)
            for t, b, s in product(tops, bottoms, shoes)
        ]

        # Sort highest total score first
        scored_outfits.sort(key=lambda x: x["total_score"], reverse=True)
        return scored_outfits[:top_k]


if __name__ == "__main__":
    # Quick local demo using dummy embeddings (no GPU or Pinterest key required!)
    matcher = OutfitMatcher()

    if not matcher.style_centroids:
        print("Tip: Run `python src/trends/style_ingestor.py` first to create data/trends_db.json.")
    else:
        rng = np.random.default_rng(42)

        def mock_vec() -> np.ndarray:
            v = rng.standard_normal(512).astype(np.float32)
            return v / np.linalg.norm(v)

        sample_closet = [
            {"name": "Black Tailored Blazer", "category": "top", "rgb": (20, 20, 22), "embedding": mock_vec()},
            {"name": "Olive Utility Fleece", "category": "top", "rgb": (85, 107, 47), "embedding": mock_vec()},
            {"name": "Cream Cable Knit Sweater", "category": "top", "rgb": (245, 240, 220), "embedding": mock_vec()},
            {"name": "Straight Leg Vintage Denim", "category": "bottom", "rgb": (70, 95, 130), "embedding": mock_vec()},
            {"name": "Beige Tailored Chinos", "category": "bottom", "rgb": (210, 195, 165), "embedding": mock_vec()},
            {"name": "Brown Leather Loafers", "category": "shoes", "rgb": (101, 67, 33), "embedding": mock_vec()},
            {"name": "Trail Running Sneakers", "category": "shoes", "rgb": (60, 65, 60), "embedding": mock_vec()},
        ]

        target = "90s Minimalist"
        print(f"Top outfit recommendations for '{target}':\n")
        recommendations = matcher.recommend_outfits(sample_closet, target_aesthetic=target, top_k=3)
        for rank, rec in enumerate(recommendations, start=1):
            print(f"{rank}. {', '.join(rec['items'])}")
            print(
                f"   Total Score: {rec['total_score']} "
                f"(Style Sim: {rec['style_similarity']}, Color Harmony: {rec['color_harmony']})\n"
            )