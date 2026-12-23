"""
Visual Frontend for Personal Stylist ML (Streamlit)

Connects to the local FastAPI backend at http://127.0.0.1:8000 so you can:
  1. Upload clothing photos to your Virtual Closet
  2. Browse your saved garments and dominant colors
  3. Generate ranked outfits by saved aesthetic OR live text prompt

Run locally with:
    streamlit run src/ui/app.py
"""

from pathlib import Path

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Personal Stylist ML",
    page_icon="🧥",
    layout="wide",
)

st.title("Personal Stylist ML")
st.caption("Virtual Closet • Trend Ingestion • Outfit Matching")

# --- Sidebar: Upload Garments (Part 1) ---
with st.sidebar:
    st.header("1. Upload to Virtual Closet")
    with st.form("upload_form", clear_on_submit=True):
        name = st.text_input("Garment Name", placeholder="e.g., Black Tailored Blazer")
        category = st.selectbox("Category", ["top", "bottom", "shoes"])
        uploaded_file = st.file_uploader("Choose a clothing photo", type=["jpg", "jpeg", "png"])
        submitted = st.form_submit_button("Add to Closet")

        if submitted:
            if not name or not uploaded_file:
                st.warning("Please provide both a garment name and an image.")
            else:
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {"name": name, "category": category}
                    resp = requests.post(f"{API_URL}/closet/upload", data=data, files=files, timeout=180)
                    if resp.status_code == 200:
                        st.success(f"Added **{name}**!")
                    else:
                        st.error(f"Upload failed: {resp.text}")
                except Exception as e:
                    st.error(f"Could not reach API at {API_URL}: {e}")

# --- Main Tabs ---
tab_match, tab_closet = st.tabs(["Get Outfit Recommendations", "My Virtual Closet"])

# Tab 1: Outfit Matching (Part 2 + Part 3)
with tab_match:
    st.subheader("2. Match Your Wardrobe to a Style")
    mode = st.radio(
        "Choose matching mode:",
        ["Live Text-Prompt Search", "Saved Trend Centroid"],
        horizontal=True,
    )
    top_k = st.slider("Number of outfits to show", min_value=1, max_value=5, value=3)

    if mode == "Live Text-Prompt Search":
        prompt = st.text_input(
            "Describe the aesthetic you want to mimic:",
            placeholder="e.g., edgy all-black concert outfit, cozy autumn coffee run",
        )
        if st.button("Generate Outfits", type="primary"):
            if not prompt:
                st.warning("Enter a style prompt first.")
            else:
                try:
                    resp = requests.post(
                        f"{API_URL}/outfits/recommend-by-prompt",
                        json={"prompt": prompt, "top_k": top_k},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        outfits = resp.json()
                        for i, outfit in enumerate(outfits, start=1):
                            with st.container(border=True):
                                st.markdown(f"### #{i} — Score: `{outfit['total_score']}`")
                                st.write("**Pieces:** " + " + ".join(outfit["items"]))
                                c1, c2 = st.columns(2)
                                c1.metric("Style Similarity", outfit["style_similarity"])
                                c2.metric("Color Harmony", outfit["color_harmony"])
                    else:
                        st.error(resp.json().get("detail", resp.text))
                except Exception as e:
                    st.error(f"Error connecting to API: {e}")
    else:
        try:
            styles_resp = requests.get(f"{API_URL}/trends/styles", timeout=10)
            available_styles = styles_resp.json().get("available_styles", [])
        except Exception:
            available_styles = []

        if not available_styles:
            st.info("No saved styles found. Run `python src/trends/style_ingestor.py` first.")
        else:
            chosen_style = st.selectbox("Select a saved aesthetic:", available_styles)
            if st.button("Generate Outfits", type="primary"):
                try:
                    resp = requests.post(
                        f"{API_URL}/outfits/recommend",
                        json={"target_aesthetic": chosen_style, "top_k": top_k},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        outfits = resp.json()
                        for i, outfit in enumerate(outfits, start=1):
                            with st.container(border=True):
                                st.markdown(f"### #{i} — Score: `{outfit['total_score']}`")
                                st.write("**Pieces:** " + " + ".join(outfit["items"]))
                                c1, c2 = st.columns(2)
                                c1.metric("Style Similarity", outfit["style_similarity"])
                                c2.metric("Color Harmony", outfit["color_harmony"])
                    else:
                        st.error(resp.json().get("detail", resp.text))
                except Exception as e:
                    st.error(f"Error connecting to API: {e}")

# Tab 2: Browse Virtual Closet
with tab_closet:
    st.subheader("Saved Garments")
    try:
        items_resp = requests.get(f"{API_URL}/closet/items", timeout=10)
        items = items_resp.json() if items_resp.status_code == 200 else []
    except Exception:
        items = []
        st.error(f"Could not connect to FastAPI backend at {API_URL}. Make sure Uvicorn is running.")

    if not items:
        st.info("Your virtual closet is empty. Upload a top, bottom, and shoes from the sidebar!")
    else:
        cols = st.columns(3)
        for idx, item in enumerate(items):
            with cols[idx % 3]:
                with st.container(border=True):
                    img_path = Path(item["processed_path"])
                    if img_path.exists():
                        st.image(str(img_path), use_container_width=True)
                    st.markdown(f"**{item['name']}**")
                    st.caption(f"Category: `{item['category']}` • RGB: `{item['dominant_rgb']}`")