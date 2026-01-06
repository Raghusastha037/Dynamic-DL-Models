import os, json, tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from app.create_model import build_image_model, build_sequence_model
from config import IMG_SIZE, BATCH_SIZE, EPOCHS

OPTIMIZERS = {
    "adam": tf.keras.optimizers.Adam,
    "sgd": lambda: tf.keras.optimizers.SGD(0.01, momentum=0.9),
    "rmsprop": tf.keras.optimizers.RMSprop,
    "adagrad": tf.keras.optimizers.Adagrad,
    "adamax": tf.keras.optimizers.Adamax,
    "nadam": tf.keras.optimizers.Nadam
}


# ================= IMAGE TRAINING =================
def train_image_model(model_name, dataset_path, optimizers):

    dataset_path = dataset_path.strip().strip('"').strip("'")

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    # ✅ ALWAYS categorical (STABLE)
    train_gen = datagen.flow_from_directory(
        directory=dataset_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training"
    )

    val_gen = datagen.flow_from_directory(
        directory=dataset_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation"
    )

    num_classes = train_gen.num_classes
    class_indices = train_gen.class_indices

    best_acc, best_model, best_opt = 0.0, None, None

    for opt in optimizers.split(","):
        opt = opt.strip().lower()
        if opt not in OPTIMIZERS:
            continue

        print(f"🚀 Training with optimizer: {opt}")

        model = build_image_model(
            name=model_name,
            num_classes=num_classes,
            activation="softmax"
        )

        model.compile(
            optimizer=OPTIMIZERS[opt](),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS
        )

        acc = max(history.history["val_accuracy"])
        if acc > best_acc:
            best_acc, best_model, best_opt = acc, model, opt

    os.makedirs("saved_models", exist_ok=True)

    model_path = f"saved_models/{model_name}_{best_opt}.h5"
    best_model.save(model_path)

    with open(model_path.replace(".h5", "_labels.json"), "w") as f:
        json.dump({v: k for k, v in class_indices.items()}, f)

    return {
        "model_path": model_path,
        "best_optimizer": best_opt,
        "best_accuracy": round(best_acc, 4),
        "num_classes": num_classes,
        "classes": list(class_indices.keys())
    }


# ================= CSV TRAINING (RNN / LSTM) =================
def train_csv_model(model_name, X, y):

    model = build_sequence_model(model_name, (X.shape[1], X.shape[2]))
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(X, y, epochs=EPOCHS)

    os.makedirs("saved_models", exist_ok=True)
    path = f"saved_models/{model_name}_csv.h5"
    model.save(path)

    return path
