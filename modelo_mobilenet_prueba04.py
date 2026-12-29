"""MobileNetV2 prueba 04: cabeza de 64 neuronas, sin L2.

Cambio único respecto a la prueba 02: Dense(256) -> Dense(64).
"""
from keras.applications import MobileNetV2
from keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from keras.models import Model
from keras.optimizers import Adam

TAMANO_ENTRADA = (150, 150, 3)
TASA_APRENDIZAJE = 0.00005
TASA_DROPOUT = 0.2
UNIDADES_DENSAS = 64


def crear_modelo_mobilenet():
    base = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=TAMANO_ENTRADA
    )
    base.trainable = False
    entrada = Input(shape=TAMANO_ENTRADA)
    x = base(entrada, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(UNIDADES_DENSAS, activation="relu")(x)
    x = Dropout(TASA_DROPOUT)(x)
    salida = Dense(2, activation="softmax")(x)
    modelo = Model(inputs=entrada, outputs=salida)
    modelo.compile(
        optimizer=Adam(learning_rate=TASA_APRENDIZAJE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


if __name__ == "__main__":
    crear_modelo_mobilenet().summary()
