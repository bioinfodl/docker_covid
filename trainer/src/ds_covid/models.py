"""
Deep Learning Models for COVID-19 Radiography Analysis
"""

from typing import Optional, Tuple

import tensorflow as tf
from tensorflow.keras import Model, layers

CNN, INCEPTION_V3 = "cnn", "inception_v3"


def compile_classifier(model: tf.keras.Model, learning_rate: float) -> None:
    """Set the optimizer, loss and metric shared by every classifier."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def build_cnn(
    input_shape: Tuple[int, int, int] = (256, 256, 1),
    num_classes: int = 4,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    CNN pour la classification COVID-19 : 4 blocs conv (32/64/128/256) + BatchNorm
    + GlobalAveragePooling, validé dans train.ipynb sur le dataset masqué/cropped/CLAHE.

    Pas d'augmentation intégrée au modèle : train.py transforme les images à la volée
    (ds_covid.augmentation).

    Args:
        input_shape: forme des images en entrée (H, W, C)
        num_classes: nombre de classes à prédire

    Returns:
        Modèle Keras compilé
    """
    inputs = tf.keras.Input(shape=input_shape)

    x = inputs
    for filters in [32, 64, 128, 256]:
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="covid_cnn")
    compile_classifier(model, learning_rate)
    return model


def build_inception(
    input_shape: Tuple[int, int, int] = (256, 256, 1),
    num_classes: int = 4,
    weights: Optional[str] = "imagenet",
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """InceptionV3 with a new output layer. Returns (model, base), not compiled.

    `base` shares its layers with `model`: freezing them freezes the model. They are not
    nested in a sub-model, because Grad-CAM in the API looks for the last convolution map
    among the layers of the model.

    `weights=None`: random weights, no download (tests).
    """
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Concatenate()([inputs, inputs, inputs])  # ImageNet weights expect 3 channels
    base = tf.keras.applications.InceptionV3(input_tensor=x, include_top=False, weights=weights)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name="covid_inception_v3"), base


def set_base_trainable(base: tf.keras.Model, trainable: bool) -> None:
    """Freeze or release a pretrained network. Compile the model again afterwards.

    Its BatchNormalization layers always stay frozen: they keep the statistics learned on
    ImageNet, which small batches would spoil.
    """
    for layer in base.layers:
        layer.trainable = trainable and not isinstance(layer, layers.BatchNormalization)
