"""
Part 2: Modern Style & Trend Ingestion Engine

Ingests inspiration images and text descriptions (from an API plugin like
Pinterest or a local inspiration folder), encodes them into CLIP embeddings
using the shared CLIPEmbedder from Part 1, and clusters them into distinct
aesthetic style centroids (e.g., '90s Minimalist', 'Gorpcore', 'Old Money').
"""

import json
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from dotenv import load_dotenv
from PIL import Image
from sklearn.cluster import KMeans

# Ensure we can import CLIPEmbedder from src/closet/embeddings.py
sys.path.append(str(Path(__file__).resolve().parents[1]))
from closet.embeddings import CLIPEmbedder


class StyleIngestor:
    """
    Fetches, embeds, and clusters fashion trend inspiration into
    reusable style vectors for Part 3 (The Matching Engine).
    """

    def __init__(self, embedder: Optional[CLIPEmbedder] = None, db_path: str = "data/trends_db.json"):
        load_dotenv()  # Load UNSPLASH_ACCESS_KEY from root .env file if present
        self.embedder = embedder if embedder is not None else CLIPEmbedder(device="cpu")
        self.db_path = Path(db_path)
        self.style_records: List[Dict] = []

    def fetch_from_unsplash_api(
        self,
        query: str,
        access_key: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict]:
        """
        Fetches fashion inspiration photos from the Unsplash Search API.
        Reads `UNSPLASH_ACCESS_KEY` from your .env file if `access_key` is not passed.
        Returns a list of metadata dicts: [{'id', 'title', 'image_url', 'source'}].
        """
        import requests

        key = access_key or os.getenv("UNSPLASH_ACCESS_KEY")
        if not key:
            raise ValueError(
                "Missing Unsplash Access Key. Add UNSPLASH_ACCESS_KEY=your_key to your root .env file."
            )

        url = "https://api.unsplash.com/search/photos"
        headers = {"Authorization": f"Client-ID {key}"}
        params = {"query": query, "per_page": min(limit, 30), "orientation": "portrait"}

        try:
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            photos = []
            for item in data.get("results", []):
                photos.append({
                    "id": item.get("id"),
                    "title": item.get("alt_description") or item.get("description") or query,
                    "image_url": item.get("urls", {}).get("small"),
                    "source": "unsplash_api",
                })
            return photos
        except Exception as e:
            raise RuntimeError(f"Unsplash API request failed for '{query}': {e}")

    def ingest_from_unsplash(
        self,
        queries_by_aesthetic: Dict[str, str],
        limit_per_aesthetic: int = 8,
    ) -> None:
        """
        Fetches inspiration photos from Unsplash for each aesthetic, downloads
        them in memory, and encodes both the image and caption into CLIP vectors.
        """
        import requests

        print("Ingesting style inspiration from Unsplash API...")
        for aesthetic_name, search_query in queries_by_aesthetic.items():
            photos = self.fetch_from_unsplash_api(search_query, limit=limit_per_aesthetic)
            added = 0

            for photo in photos:
                img_url = photo.get("image_url")
                if not img_url:
                    continue
                try:
                    img_resp = requests.get(img_url, timeout=10)
                    img_resp.raise_for_status()
                    img = Image.open(BytesIO(img_resp.content)).convert("RGB")

                    # Save temporarily or encode via BytesIO/temp path for CLIPEmbedder
                    temp_path = Path("data/raw/_temp_unsplash.jpg")
                    temp_path.parent.mkdir(parents=True, exist_ok=True)
                    img.save(temp_path)

                    vec = self.embedder.embed_image(temp_path)
                    self.style_records.append({
                        "aesthetic": aesthetic_name,
                        "description": photo["title"],
                        "source": "unsplash_api",
                        "image_url": img_url,
                        "embedding": vec.tolist(),
                    })
                    added += 1
                except Exception as e:
                    print(f"  - Skipped photo {photo.get('id')}: {e}")

            print(f"  - Added {added} image vector(s) for '{aesthetic_name}'")

    def ingest_local_folder(self, base_dir: str = "data/inspiration") -> None:
        """
        Reads manually saved moodboard images from subfolders named after each aesthetic
        (e.g., data/inspiration/90s_minimalist/*.jpg) and encodes them into CLIP vectors.
        Great for comparing curated local moodboards against Unsplash/Pexels API results.
        """
        root = Path(base_dir)
        if not root.exists():
            raise FileNotFoundError(f"Inspiration folder '{base_dir}' not found.")

        print(f"Ingesting local moodboard images from '{base_dir}'...")
        for aesthetic_dir in root.iterdir():
            if not aesthetic_dir.is_dir():
                continue
            aesthetic_name = aesthetic_dir.name.replace("_", " ").title()
            image_paths = (
                list(aesthetic_dir.glob("*.jpg"))
                + list(aesthetic_dir.glob("*.jpeg"))
                + list(aesthetic_dir.glob("*.png"))
            )
            for img_path in image_paths:
                try:
                    vec = self.embedder.embed_image(img_path)
                    self.style_records.append({
                        "aesthetic": aesthetic_name,
                        "description": img_path.stem,
                        "source": "local_folder",
                        "embedding": vec.tolist(),
                    })
                except Exception as e:
                    print(f"  - Skipped {img_path.name}: {e}")
            print(f"  - Added {len(image_paths)} image vector(s) for '{aesthetic_name}'")

    def fetch_from_pinterest_api(self, access_token: str, board_id: str, limit: int = 20) -> List[Dict]:
        """
        Placeholder adapter for the official Pinterest v5 API.
        Requires a developer access token and board_id.
        Returns a list of metadata dicts: [{'id', 'title', 'image_url', 'source'}]
        """
        import requests

        url = f"https://api.pinterest.com/v5/boards/{board_id}/pins"
        headers = {"Authorization": f"Bearer {access_token}"}
        params = {"page_size": limit}

        try:
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            pins = []
            for item in data.get("items", []):
                media = item.get("media", {}).get("images", {}).get("600x", {})
                pins.append({
                    "id": item.get("id"),
                    "title": item.get("title") or item.get("description") or "Untitled Style",
                    "image_url": media.get("url"),
                    "source": "pinterest_api",
                })
            return pins
        except Exception as e:
            raise RuntimeError(f"Pinterest API request failed: {e}")

    def ingest_local_prompts(self, prompts_by_aesthetic: Dict[str, List[str]]) -> None:
        """
        Local learning mode (no API keys required!):
        Converts curated trend text descriptions into normalized CLIP vectors
        and stores them in memory.
        """
        print("Ingesting style prompts into CLIP embedding space...")
        for aesthetic_name, descriptions in prompts_by_aesthetic.items():
            for desc in descriptions:
                vec = self.embedder.embed_text(desc)
                self.style_records.append({
                    "aesthetic": aesthetic_name,
                    "description": desc,
                    "source": "local_prompt",
                    "embedding": vec.tolist(),
                })
            print(f"  - Added {len(descriptions)} reference(s) for '{aesthetic_name}'")

    def compute_style_centroids(self, n_clusters: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Groups ingested embeddings into style centroids.
        If `n_clusters` is provided, runs unsupervised K-Means clustering.
        Otherwise, averages vectors grouped by their `aesthetic` label.
        """
        if not self.style_records:
            raise ValueError("No style records ingested yet! Run ingest_local_prompts() first.")

        embeddings = np.array([r["embedding"] for r in self.style_records], dtype=np.float32)
        centroids: Dict[str, np.ndarray] = {}

        if n_clusters is not None:
            k = min(n_clusters, len(embeddings))
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(embeddings)
            for idx, center in enumerate(kmeans.cluster_centers_):
                # Re-normalize centroid so cosine similarity stays accurate
                norm = np.linalg.norm(center)
                centroids[f"cluster_{idx}"] = center / norm if norm > 0 else center
        else:
            grouped: Dict[str, List[np.ndarray]] = {}
            for r in self.style_records:
                label = r["aesthetic"]
                grouped.setdefault(label, []).append(np.array(r["embedding"], dtype=np.float32))

            for label, vecs in grouped.items():
                mean_vec = np.mean(vecs, axis=0)
                norm = np.linalg.norm(mean_vec)
                centroids[label] = mean_vec / norm if norm > 0 else mean_vec

        return centroids

    def save_style_db(self, centroids: Dict[str, np.ndarray]) -> None:
        """
        Saves the computed style centroids and metadata to a lightweight local JSON file.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "centroids": {name: vec.tolist() for name, vec in centroids.items()},
            "record_count": len(self.style_records),
        }
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved {len(centroids)} style centroid(s) to {self.db_path}")


if __name__ == "__main__":
    # Sample modern-day aesthetics to test locally without needing API keys yet
    sample_trends = {
        "90s Minimalist": [
            "sleek black tailored blazer with simple white tee",
            "straight leg vintage denim minimalist outfit",
            "neutral monochrome grey knit sweater",
        ],
        "Gorpcore": [
            "technical waterproof shell jacket outdoor hiking style",
            "olive cargo pants with trail running sneakers",
            "utility fleece pullover outdoorsy streetwear",
        ],
        "Old Money": [
            "cream cable knit sweater draped over shoulders",
            "beige tailored chinos with brown leather loafers",
            "classic navy polo shirt quiet luxury aesthetic",
        ],
    }

    ingestor = StyleIngestor()

    # Automatically use Unsplash if UNSPLASH_ACCESS_KEY is set in your .env file!
    if os.getenv("UNSPLASH_ACCESS_KEY"):
        unsplash_queries = {
            "90s Minimalist": "90s minimalist fashion outfit",
            "Gorpcore": "gorpcore streetwear outfit",
            "Old Money": "old money aesthetic fashion",
        }
        ingestor.ingest_from_unsplash(unsplash_queries, limit_per_aesthetic=15)
    else:
        print("No UNSPLASH_ACCESS_KEY found in .env — falling back to local text prompts.")
        ingestor.ingest_local_prompts(sample_trends)

    centroids = ingestor.compute_style_centroids()
    ingestor.save_style_db(centroids)
    print("\nPart 2 complete! Ready to feed these centroids into Part 3 (Matching Engine).")