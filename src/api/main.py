"""
FastAPI Backend: Personal Stylist ML Pipeline

Wires together:
  - Part 1: Virtual Closet Preprocessing & CLIP Embeddings
  - Part 2: Trend & Style Centroids (loaded from data/trends_db.json)
  - Part 3: Wardrobe-to-Style Outfit Matching Engine

Run locally with:
    uvicorn src.api.main:app --reload
Then open interactive docs at:
    http://127.0.0.1:8000/docs"""
import json
import shutil
import sys
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

# Ensure `src/` modules are importable
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from closet.embeddings import CLIPEmbedder
from closet.preprocess import extract_dominant_color, remove_background_and_resize
from matcher.outfit_matcher import OutfitMatcher

app = FastAPI(
    title="Personal Stylist ML API",
    description="Three-part ML pipeline for virtual closet analysis, trend ingestion, and outfit matching.",
    version="1.0.0",
)

# Directories for local uploads
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
CLOSET_DB_PATH = Path("data/closet_db.json")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Global model handles initialized at startup
embedder: Optional[CLIPEmbedder] = None
matcher: Optional[OutfitMatcher] = None

# In-memory closet store (backed by data/closet_db.json for persistence)
virtual_closet: List[Dict] = []


def save_closet_db() -> None:
    """Persists the virtual closet (including CLIP embeddings) to data/closet_db.json."""
    CLOSET_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    serializable = [
        {
            "name": item["name"],
            "category": item["category"],
            "rgb": list(item["rgb"]),
            "processed_path": item["processed_path"],
            "embedding": item["embedding"].tolist(),
        }
        for item in virtual_closet
    ]
    with open(CLOSET_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def load_closet_db() -> List[Dict]:
    """Loads previously uploaded closet items from data/closet_db.json if it exists."""
    if not CLOSET_DB_PATH.exists():
        return []
    try:
        with open(CLOSET_DB_PATH, "r", encoding="utf-8") as f:
            raw_items = json.load(f)
        return [
            {
                "name": item["name"],
                "category": item["category"],
                "rgb": tuple(item["rgb"]),
                "processed_path": item["processed_path"],
                "embedding": np.array(item["embedding"], dtype=np.float32),
            }
            for item in raw_items
        ]
    except Exception as e:
        print(f"Warning: Could not load closet DB: {e}")
        return []


@app.on_event("startup")
def load_models() -> None:
    """
    Loads the CLIP model, Part 2 trend centroids, and persisted closet once when the server starts.
    """
    global embedder, matcher, virtual_closet
    try:
        embedder = CLIPEmbedder(device="cpu")
    except Exception as e:
        print(f"Warning: Could not load CLIPEmbedder at startup: {e}")

    matcher = OutfitMatcher(trends_db_path="data/trends_db.json")
    virtual_closet = load_closet_db()
    print(f"Loaded {len(virtual_closet)} item(s) from {CLOSET_DB_PATH}")


class RecommendRequest(BaseModel):
    target_aesthetic: str
    top_k: int = 3


class PromptRecommendRequest(BaseModel):
    prompt: str
    top_k: int = 3


class OutfitRecommendation(BaseModel):
    items: List[str]
    style_similarity: float
    color_harmony: float
    total_score: float


@app.get("/", tags=["Health"])
def health_check() -> Dict[str, str]:
    return {"status": "ok", "message": "Personal Stylist ML API is running."}


@app.post("/closet/upload", tags=["Part 1: Virtual Closet"])
async def upload_garment(
    name: str = Form(..., description="Display name, e.g., 'Black Tailored Blazer'"),
    category: str = Form(..., description="One of: 'top', 'bottom', 'shoes'"),
    file: UploadFile = File(..., description="Clothing photo (JPG/PNG)"),
) -> Dict:
    """
    Part 1 Endpoint:
      1. Saves the uploaded photo to data/raw/
      2. Removes background & resizes to 224x224 in data/processed/
      3. Extracts the dominant RGB color via K-Means
      4. Generates a 512-dim CLIP embedding and stores the item in the virtual closet
    """
    if category not in {"top", "bottom", "shoes"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid category. Must be one of: 'top', 'bottom', 'shoes'.",
        )

    if embedder is None:
        raise HTTPException(status_code=503, detail="CLIP embedder is not initialized.")

    try:
        safe_filename = Path(file.filename or "garment.jpg").name
        raw_path = RAW_DIR / safe_filename
        processed_path = PROCESSED_DIR / f"clean_{safe_filename}"

        with open(raw_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Preprocess image & extract color
        clean_img = remove_background_and_resize(str(raw_path), str(processed_path))
        dominant_rgb: Tuple[int, int, int] = extract_dominant_color(clean_img)

        # Generate CLIP embedding
        embedding: np.ndarray = embedder.embed_image(processed_path)

        item_record = {
            "name": name,
            "category": category,
            "rgb": dominant_rgb,
            "processed_path": str(processed_path),
            "embedding": embedding,
        }
        virtual_closet.append(item_record)
        save_closet_db()

        return {
            "message": f"Added '{name}' to your virtual closet.",
            "category": category,
            "dominant_rgb": dominant_rgb,
            "processed_path": str(processed_path),
            "closet_size": len(virtual_closet),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process garment: {e}")


@app.get("/closet/items", tags=["Part 1: Virtual Closet"])
def list_closet_items() -> List[Dict]:
    """
    Lists all garments currently stored in the virtual closet (omitting raw vectors).
    """
    return [
        {
            "name": item["name"],
            "category": item["category"],
            "dominant_rgb": item["rgb"],
            "processed_path": item["processed_path"],
        }
        for item in virtual_closet
    ]


@app.get("/trends/styles", tags=["Part 2: Trends"])
def list_available_styles() -> Dict[str, List[str]]:
    """
    Part 2 Endpoint: Returns all available modern-day style centroids loaded from data/trends_db.json.
    """
    if matcher is None or not matcher.style_centroids:
        return {"available_styles": []}
    return {"available_styles": list(matcher.style_centroids.keys())}


@app.post("/outfits/recommend", response_model=List[OutfitRecommendation], tags=["Part 3: Matching"])
def recommend_outfits(req: RecommendRequest) -> List[Dict]:
    """
    Part 3 Endpoint: Matches the user's virtual closet against the target aesthetic
    and returns the top_k ranked (top + bottom + shoes) outfits.
    """
    if matcher is None or not matcher.style_centroids:
        raise HTTPException(
            status_code=400,
            detail="No style centroids loaded. Run `python src/trends/style_ingestor.py` first.",
        )

    try:
        return matcher.recommend_outfits(
            closet_items=virtual_closet,
            target_aesthetic=req.target_aesthetic,
            top_k=req.top_k,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Matching error: {e}")

@app.post(
    "/outfits/recommend-by-prompt",
    response_model=List[OutfitRecommendation],
    tags=["Part 3: Matching"],
)
def recommend_outfits_by_prompt(req: PromptRecommendRequest) -> List[Dict]:
    """
    Live Text-Prompt Search: Embeds ANY user-provided aesthetic description on the fly
    (e.g., 'edgy all-black concert outfit') and ranks valid outfits from your closet.
    """
    if embedder is None or matcher is None:
        raise HTTPException(status_code=503, detail="Models are not initialized.")

    tops = [item for item in virtual_closet if item["category"] == "top"]
    bottoms = [item for item in virtual_closet if item["category"] == "bottom"]
    shoes = [item for item in virtual_closet if item["category"] == "shoes"]

    if not (tops and bottoms and shoes):
        raise HTTPException(
            status_code=400,
            detail="Closet must contain at least one 'top', one 'bottom', and one 'shoes' item.",
        )

    try:
        # Embed the free-text aesthetic prompt into CLIP's 512-dim space
        target_vec = embedder.embed_text(req.prompt)

        scored_outfits = [
            matcher.score_outfit([t, b, s], target_vec)
            for t, b, s in product(tops, bottoms, shoes)
        ]
        scored_outfits.sort(key=lambda x: x["total_score"], reverse=True)
        return scored_outfits[: req.top_k]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prompt matching error: {e}")