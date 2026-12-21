from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_model(class_count):
    inputs = keras.Input((64, 64, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    x = layers.Flatten()(x)
    for units in (512, 256, 128):
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(1e-4), use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mlp_regularized")
