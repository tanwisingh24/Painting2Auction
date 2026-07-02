"""
Painting2Auction — Training Script (run this in Google Colab, same as your project)

This trains the three models described in Chapter 3.3 of the report:
1. Siamese CNN  -> contrastive loss, on similar/dissimilar painting pairs
2. LSTM         -> MSE loss, on price sequences
3. Fusion model -> MSE loss, on (image, price-sequence) -> final price

After training, it saves .h5 weight files that the Streamlit app loads for inference.
Update DATA_DIR / CSV paths below to match your dataset (6,682 images, 50 artists).
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from models.architecture import build_all_models, contrastive_loss
from utils import load_and_preprocess_image, build_price_sequence

# ---------------------------------------------------------------------------
# CONFIG — edit these paths to match your Colab dataset structure
# ---------------------------------------------------------------------------
DATA_DIR = "data/images"                 # folder containing painting images
METADATA_CSV = "data/metadata.csv"       # columns: image_path, artist, year, price
PAIRS_CSV = "data/pairs.csv"             # columns: image_a, image_b, label (1=similar, 0=different)
SEQ_LEN = 10
BATCH_SIZE = 32
EPOCHS_SIAMESE = 15
EPOCHS_LSTM = 30
EPOCHS_FUSION = 20
OUTPUT_DIR = "saved_models"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def train_siamese(models):
    pairs_df = pd.read_csv(PAIRS_CSV)
    imgs_a, imgs_b, labels = [], [], []
    for _, row in pairs_df.iterrows():
        imgs_a.append(load_and_preprocess_image(os.path.join(DATA_DIR, row["image_a"])))
        imgs_b.append(load_and_preprocess_image(os.path.join(DATA_DIR, row["image_b"])))
        labels.append(row["label"])

    X_a, X_b, y = np.array(imgs_a), np.array(imgs_b), np.array(labels)
    Xa_train, Xa_val, Xb_train, Xb_val, y_train, y_val = train_test_split(
        X_a, X_b, y, test_size=0.2, random_state=42
    )

    siamese_model = models["siamese_model"]
    siamese_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=contrastive_loss(margin=1.0))
    siamese_model.fit(
        [Xa_train, Xb_train], y_train,
        validation_data=([Xa_val, Xb_val], y_val),
        batch_size=BATCH_SIZE, epochs=EPOCHS_SIAMESE,
    )
    models["cnn_backbone"].save_weights(os.path.join(OUTPUT_DIR, "cnn_backbone.weights.h5"))
    print("Saved cnn_backbone weights.")


def train_lstm(models):
    meta = pd.read_csv(METADATA_CSV)
    sequences, targets = [], []
    for artist, group in meta.groupby("artist"):
        group = group.sort_values("year")
        prices = group["price"].tolist()
        years = group["year"].tolist()
        for i in range(1, len(prices)):
            hist_prices = prices[:i]
            hist_years = years[:i]
            seq, (pmin, prange) = build_price_sequence(hist_prices, hist_years, SEQ_LEN)
            target = (prices[i] - pmin) / prange
            sequences.append(seq)
            targets.append(target)

    X = np.array(sequences)
    y = np.array(targets)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    lstm_model = models["lstm_model"]
    lstm_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    lstm_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE, epochs=EPOCHS_LSTM,
    )
    models["lstm_feature_extractor"].save_weights(os.path.join(OUTPUT_DIR, "lstm_feature_extractor.weights.h5"))
    print("Saved lstm_feature_extractor weights.")


def train_fusion(models):
    meta = pd.read_csv(METADATA_CSV)
    imgs, seqs, targets = [], [], []
    for artist, group in meta.groupby("artist"):
        group = group.sort_values("year")
        prices = group["price"].tolist()
        years = group["year"].tolist()
        paths = group["image_path"].tolist()
        for i in range(1, len(prices)):
            hist_prices = prices[:i]
            hist_years = years[:i]
            seq, (pmin, prange) = build_price_sequence(hist_prices, hist_years, SEQ_LEN)
            target = (prices[i] - pmin) / prange
            img = load_and_preprocess_image(os.path.join(DATA_DIR, paths[i]))
            imgs.append(img)
            seqs.append(seq)
            targets.append(target)

    X_img, X_seq, y = np.array(imgs), np.array(seqs), np.array(targets)
    Xi_train, Xi_val, Xs_train, Xs_val, y_train, y_val = train_test_split(
        X_img, X_seq, y, test_size=0.2, random_state=42
    )

    fusion_model = models["fusion_model"]
    fusion_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="mse", metrics=["mae"])
    fusion_model.fit(
        [Xi_train, Xs_train], y_train,
        validation_data=([Xi_val, Xs_val], y_val),
        batch_size=BATCH_SIZE, epochs=EPOCHS_FUSION,
    )
    fusion_model.save(os.path.join(OUTPUT_DIR, "fusion_model.keras"))
    print("Saved full fusion_model.")


if __name__ == "__main__":
    models = build_all_models(seq_len=SEQ_LEN)
    print("Step 1/3: Training Siamese CNN...")
    train_siamese(models)
    print("Step 2/3: Training LSTM...")
    train_lstm(models)
    print("Step 3/3: Training Fusion model...")
    train_fusion(models)
    print(f"\nAll done. Weights saved in ./{OUTPUT_DIR}/ — download this folder from Colab")
    print("and place it inside the Streamlit app's 'saved_models/' folder before deploying.")
