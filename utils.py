"""
Preprocessing helpers matching Chapter 3.1 of the report:
- Images resized to 224x224 and normalized to [0,1]
- Price sequences arranged chronologically per artist
"""

import numpy as np
from PIL import Image

IMG_SIZE = 224


def load_and_preprocess_image(image_file):
    """Load an image (path or file-like object) and preprocess to model input format."""
    img = Image.open(image_file).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype("float32") / 255.0
    return arr


def build_price_sequence(prices, years, seq_len=10):
    """
    Build a (seq_len, 2) sequence of [normalized_price, normalized_year] pairs.
    Pads with zeros at the front if fewer than seq_len historical points are given.
    prices: list of past auction prices (most recent last)
    years:  list of corresponding years
    """
    prices = np.array(prices, dtype="float32")
    years = np.array(years, dtype="float32")

    if len(prices) == 0:
        return np.zeros((seq_len, 2), dtype="float32"), (0.0, 1.0)

    price_min, price_max = prices.min(), prices.max()
    price_range = price_max - price_min if price_max > price_min else 1.0
    norm_prices = (prices - price_min) / price_range

    year_min, year_max = years.min(), years.max()
    year_range = year_max - year_min if year_max > year_min else 1.0
    norm_years = (years - year_min) / year_range

    seq = np.stack([norm_prices, norm_years], axis=1)

    if len(seq) < seq_len:
        pad = np.zeros((seq_len - len(seq), 2), dtype="float32")
        seq = np.vstack([pad, seq])
    else:
        seq = seq[-seq_len:]

    return seq.astype("float32"), (price_min, price_range)


def denormalize_price(norm_price, price_min, price_range):
    return norm_price * price_range + price_min
