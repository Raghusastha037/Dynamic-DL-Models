import tensorflow as tf
import json


def load_model_with_labels(path):
    model = tf.keras.models.load_model(path)
    with open(path.replace(".h5", "_labels.json")) as f:
        labels = json.load(f)
    return model, labels
