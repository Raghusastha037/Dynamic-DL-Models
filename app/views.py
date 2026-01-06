from fastapi import APIRouter, UploadFile, File
import numpy as np, tensorflow as tf
from app.train_model import train_image_model, train_csv_model
from app.preprocess import preprocess_image, preprocess_csv
from app.models import load_model_with_labels

router = APIRouter()


# ================= IMAGE =================
@router.post("/train-image")
def train_image(dataset_path: str, model: str, optimizers: str):
    return train_image_model(model, dataset_path, optimizers)


@router.post("/predict-image")
def predict_image(model_path: str, file: UploadFile = File(...)):
    model, labels = load_model_with_labels(model_path)

    img = preprocess_image(file.file)
    preds = model.predict(img)[0]

    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))

    return {
        "prediction": labels[str(idx)],
        "confidence": round(confidence, 4)
    }

# ================= CSV =================
@router.post("/train-csv")
def train_csv(model: str, file: UploadFile = File(...)):
    X, y, target = preprocess_csv(file.file)
    path = train_csv_model(model, X, y)
    return {"model_path": path, "target": target}


@router.post("/predict-csv")
def predict_csv(model_path: str, file: UploadFile = File(...)):
    model = tf.keras.models.load_model(model_path)
    X, _, _ = preprocess_csv(file.file)

    probability = float(model.predict(X[-1:])[0][0])

    threshold = 0.5
    decision = "Approved" if probability >= threshold else "Not Approved"

    return {
        "probability": round(probability, 4),
        "decision": decision,
        "threshold": threshold
    }

