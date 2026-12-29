"""MobileNetV2 - Prueba 05: misma arquitectura de la prueba 02.

No se altera la arquitectura: Dense(256), Dropout(0.2), Adam LR=5e-5,
base ImageNet congelada. La exclusion es exclusiva del script de entrenamiento.
"""
from keras.applications import MobileNetV2
from keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from keras.models import Model
from keras.optimizers import Adam

TAMANO_ENTRADA = (150, 150, 3)
TASA_APRENDIZAJE = 0.00005


def crear_modelo_mobilenet():
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=TAMANO_ENTRADA)
    base.trainable = False
    entrada = Input(shape=TAMANO_ENTRADA)
    x = base(entrada, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.2)(x)
    salida = Dense(2, activation="softmax")(x)
    modelo = Model(entrada, salida)
    modelo.compile(optimizer=Adam(learning_rate=TASA_APRENDIZAJE),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo


if __name__ == "__main__":
    crear_modelo_mobilenet().summary()
