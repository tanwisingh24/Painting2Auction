# Painting2Auction 🎨
### Art Price Prediction using Siamese CNN and LSTM

A web app implementation of the hybrid deep learning system described in the *Painting2Auction* project report (IILM University, B.Tech CSE, 2025-26). Combines a **Siamese CNN** (visual similarity learning) with an **LSTM** (temporal price-trend modelling), fused together to predict artwork auction prices.

**Reported performance:** Siamese CNN accuracy 92.33% · Fusion model RMSE 0.0204 (normalized) · LSTM RMSE ₹50,653 (actual price)

---

## Project structure

```
painting2auction/
├── app.py                     # Streamlit web app (deploy this)
├── train.py                   # Training script — run in Google Colab
├── utils.py                   # Image / price-sequence preprocessing
├── requirements.txt
├── models/
│   ├── architecture.py        # Siamese CNN + LSTM + Fusion model definitions
│   └── __init__.py
├── data/                      # Put your dataset here (not committed to git)
└── saved_models/              # Trained weights go here (download from Colab)
```

---

## 1. Get your trained weights from Colab

Your existing Colab notebook trains the models but by default doesn't save them to disk. Add this **at the end of your Colab notebook**, after training each model:

```python
# after training the CNN backbone used inside your Siamese model
cnn_backbone.save_weights("saved_models/cnn_backbone.weights.h5")

# after training the LSTM
lstm_feature_extractor.save_weights("saved_models/lstm_feature_extractor.weights.h5")

# after training the fusion model
fusion_model.save("saved_models/fusion_model.keras")
```

Then download the whole `saved_models/` folder from Colab (zip it first):

```python
import shutil
shutil.make_archive("saved_models", "zip", "saved_models")
from google.colab import files
files.download("saved_models.zip")
```

Unzip it into this project's root so it looks like `painting2auction/saved_models/fusion_model.keras`.

> If your Colab code uses a different architecture than `models/architecture.py` here, either (a) adjust `models/architecture.py` to match your exact layers so the weights load correctly, or (b) paste/upload your actual Colab code and I'll line up the architecture exactly.

Alternatively, you can retrain from scratch using this repo's own `train.py` — see below.

---

## 2. Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload a painting image, enter a few historical (year, price) points for the artist, and click **Predict Price**.

If `saved_models/` is empty, the app still runs (so you can demo the UI) but shows a warning that predictions are placeholders until real weights are added.

---

## 3. (Optional) Retrain using this repo's script

If you'd rather train fresh instead of reusing your Colab notebook:

1. Put your images in `data/images/`
2. Create `data/metadata.csv` with columns: `image_path, artist, year, price`
3. Create `data/pairs.csv` with columns: `image_a, image_b, label` (1 = similar artist/style, 0 = different) — used for the Siamese CNN's contrastive loss
4. Run:
   ```bash
   python train.py
   ```
   This trains all three models in sequence and saves weights to `saved_models/`.

(This is easiest to run in Colab with a GPU, same as your original notebook — just upload `train.py`, `utils.py`, and `models/` into your Colab session.)

---

## 4. Upload to GitHub

```bash
cd painting2auction
git init
git add .
git commit -m "Painting2Auction: Siamese CNN + LSTM art price prediction app"
git branch -M main
git remote add origin https://github.com/<your-username>/painting2auction.git
git push -u origin main
```

Create a `.gitignore` first so you don't commit large files:

```
saved_models/*.h5
saved_models/*.keras
data/images/
__pycache__/
*.pyc
.DS_Store
```

(Large model weight files are usually best hosted separately — see deployment note below.)

---

## 5. Deploy for free (Streamlit Community Cloud)

1. Push this repo to GitHub (step 4)
2. Go to [share.streamlit.io](https://share.streamlit.io) → sign in with GitHub
3. Click **New app** → select your repo → main file path: `app.py` → **Deploy**
4. If your `saved_models/` weights are too large for git, upload them somewhere (e.g. Hugging Face Hub, Google Drive) and add a small download step at the top of `app.py`'s `load_models()` function to fetch them at startup — happy to add that code once you know where the weights will be hosted.

---

## Notes

- The CNN backbone architecture in `models/architecture.py` is a lightweight custom CNN, not the exact ResNet mentioned in some report diagrams. If your real Colab model uses a specific pretrained backbone (e.g. `ResNet50`, `VGG16`), tell me which one and I'll swap it in so your saved weights load correctly.
- Image inputs are resized to 224×224 and normalized to [0,1], matching Section 3.1 of the report.
- Price sequences are normalized per-artist (min-max) and padded/truncated to a fixed length of 10, matching the LSTM's expected input shape.
