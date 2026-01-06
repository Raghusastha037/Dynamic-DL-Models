import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from config import IMG_SIZE, WINDOW_SIZE


# ================= IMAGE PREPROCESS =================
def preprocess_image(file):
    img = Image.open(file).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img) / 255.0
    return arr.reshape(1, IMG_SIZE, IMG_SIZE, 3)


# ================= CSV PREPROCESS =================
def preprocess_csv(file):
    df = pd.read_csv(file)

    # ---- Auto-detect target column ----
    target_candidates = ["target", "label", "y", "class", "Loan_Status"]
    target = next((c for c in target_candidates if c in df.columns), df.columns[-1])

    # ---- Encode categorical columns ----
    for col in df.columns:
        if df[col].dtype == "object":
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    # ---- Split features and target ----
    X_raw = df.drop(columns=[target]).astype("float32").values
    y_raw = df[target].astype("float32").values

    # ---- Create sequences for RNN / LSTM ----
    X, y = [], []
    for i in range(len(X_raw) - WINDOW_SIZE):
        X.append(X_raw[i:i + WINDOW_SIZE])
        y.append(y_raw[i + WINDOW_SIZE])

    return np.array(X, dtype="float32"), np.array(y, dtype="float32"), target
