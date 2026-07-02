"""
Painting2Auction — Streamlit Web App
Art Price Prediction using Siamese CNN + LSTM (Fusion Model)

Run locally:   streamlit run app.py
Deploy free:   push repo to GitHub -> streamlit.io/cloud -> "New app" -> pick repo -> app.py
"""

import os
import numpy as np
import streamlit as st
import tensorflow as tf

from models.architecture import build_all_models
from utils import load_and_preprocess_image, build_price_sequence, denormalize_price

SEQ_LEN = 10
WEIGHTS_DIR = "saved_models"

st.set_page_config(page_title="Painting2Auction", page_icon="🎨", layout="centered")


@st.cache_resource
def load_models():
    """Load model architecture and, if available, trained weights."""
    models = build_all_models(seq_len=SEQ_LEN)
    fusion_path = os.path.join(WEIGHTS_DIR, "fusion_model.keras")

    weights_loaded = False
    if os.path.exists(fusion_path):
        models["fusion_model"] = tf.keras.models.load_model(fusion_path, compile=False)
        weights_loaded = True

    return models, weights_loaded


def main():
    st.title("🎨 Painting2Auction")
    st.caption("Art Price Prediction using Siamese CNN + LSTM (Hybrid Fusion Model)")

    models, weights_loaded = load_models()

    if not weights_loaded:
        st.warning(
            "⚠️ No trained weights found in `saved_models/`. The app is running with an "
            "**untrained model**, so predictions below are placeholders only. "
            "Train the model in Colab using `train.py`, download the `saved_models/` "
            "folder, and place it in this project's root before deploying for real predictions."
        )

    with st.sidebar:
        st.header("About")
        st.write(
            "This app implements the hybrid architecture from the "
            "*Painting2Auction* project report:\n\n"
            "- **Siamese CNN** learns visual similarity (style, texture, composition)\n"
            "- **LSTM** learns temporal pricing trends\n"
            "- **Fusion layer** combines both to predict final auction price"
        )
        st.divider()
        st.subheader("Reported model performance")
        st.metric("Siamese CNN Accuracy", "92.33%")
        st.metric("Fusion Model RMSE (normalized)", "0.0204")
        st.metric("LSTM RMSE (actual price)", "₹50,653")

    st.divider()
    st.subheader("1. Upload the painting")
    image_file = st.file_uploader("Painting image", type=["jpg", "jpeg", "png"])

    st.subheader("2. Enter historical auction data for this artist")
    st.caption("Add past (year, price) points, most recent last. At least 1 point recommended.")

    if "history_rows" not in st.session_state:
        st.session_state.history_rows = [{"year": 2020, "price": 50000}]

    for i, row in enumerate(st.session_state.history_rows):
        c1, c2, c3 = st.columns([1, 1, 0.3])
        row["year"] = c1.number_input(f"Year #{i+1}", value=row["year"], key=f"year_{i}", step=1)
        row["price"] = c2.number_input(f"Price (₹) #{i+1}", value=row["price"], key=f"price_{i}", step=1000)
        if c3.button("✕", key=f"del_{i}") and len(st.session_state.history_rows) > 1:
            st.session_state.history_rows.pop(i)
            st.rerun()

    if st.button("+ Add another historical point"):
        st.session_state.history_rows.append({"year": 2023, "price": 60000})
        st.rerun()

    st.divider()

    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        if image_file is None:
            st.error("Please upload a painting image first.")
            return

        img = load_and_preprocess_image(image_file)
        img_batch = np.expand_dims(img, axis=0)

        years = [r["year"] for r in st.session_state.history_rows]
        prices = [r["price"] for r in st.session_state.history_rows]
        seq, (pmin, prange) = build_price_sequence(prices, years, seq_len=SEQ_LEN)
        seq_batch = np.expand_dims(seq, axis=0)

        pred_norm = models["fusion_model"].predict([img_batch, seq_batch], verbose=0)[0][0]
        pred_price = denormalize_price(pred_norm, pmin, prange)

        st.success("Prediction complete")
        st.metric("Predicted Auction Price", f"₹{pred_price:,.0f}")

        if not weights_loaded:
            st.info(
                "Reminder: this number comes from an untrained model and is not meaningful "
                "yet — it will become accurate once you load your trained `fusion_model.keras`."
            )


if __name__ == "__main__":
    main()
