from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, Input, SimpleRNN, LSTM
)
from tensorflow.keras.applications import (
    VGG16, VGG19, ResNet50, DenseNet121
)
from config import IMG_SIZE


# ================= IMAGE MODELS =================
def build_image_model(name, num_classes, activation="softmax"):

    output_units = num_classes

    if name == "cnn":
        return Sequential([
            Input((IMG_SIZE, IMG_SIZE, 3)),
            Conv2D(32, 3, activation="relu"),
            MaxPooling2D(),
            Conv2D(64, 3, activation="relu"),
            MaxPooling2D(),
            Flatten(),
            Dense(128, activation="relu"),
            Dense(output_units, activation=activation)
        ])

    if name == "alexnet":
        return Sequential([
            Input((IMG_SIZE, IMG_SIZE, 3)),
            Conv2D(96, 11, strides=4, activation="relu"),
            MaxPooling2D(3, 2),
            Conv2D(256, 5, activation="relu"),
            MaxPooling2D(3, 2),
            Flatten(),
            Dense(4096, activation="relu"),
            Dropout(0.5),
            Dense(output_units, activation=activation)
        ])

    pretrained = {
        "vgg16": VGG16,
        "vgg19": VGG19,
        "resnet50": ResNet50,
        "densenet": DenseNet121
    }

    base = pretrained[name](
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base.trainable = False

    return Sequential([
        base,
        Flatten(),
        Dense(256, activation="relu"),
        Dense(output_units, activation=activation)
    ])


# ================= SEQUENCE MODELS =================
def build_sequence_model(name, input_shape):

    if name == "rnn":
        return Sequential([
            SimpleRNN(64, input_shape=input_shape),
            Dense(1, activation="sigmoid")
        ])

    if name == "lstm":
        return Sequential([
            LSTM(64, input_shape=input_shape),
            Dense(1, activation="sigmoid")
        ])
