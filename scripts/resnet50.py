from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="Wood")
class ResNetPreprocess(layers.Layer):
    def call(self, inputs):
        return keras.applications.resnet50.preprocess_input(inputs)


def build_resnet50(class_count, image_size=224, weights="imagenet", seed=42):
    base = keras.applications.ResNet50(
        include_top=False, weights=weights, input_shape=(image_size, image_size, 3)
    )
    base.trainable = False
    inputs = keras.Input((image_size, image_size, 3))
    x = layers.RandomFlip("horizontal", seed=seed)(inputs)
    x = ResNetPreprocess()(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="resnet50_wood"), base


def unfreeze_last_block(base):
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith("conv5_") and not isinstance(layer, layers.BatchNormalization)
