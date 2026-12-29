"""Prueba 03: MobileNetV2 con LR 5e-5, Dropout 0.2 y L2 1e-4."""
from keras.applications import MobileNetV2
from keras.models import Model
from keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.metrics import SparseCategoricalAccuracy, SparseCategoricalCrossentropy

TAMANO_ENTRADA = (150, 150, 3)
TASA_APRENDIZAJE = 0.00005
TASA_DROPOUT = 0.2
COEFICIENTE_L2 = 0.0001


def crear_modelo_mobilenet():
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=TAMANO_ENTRADA,
    )
    base.trainable = False

    entrada = Input(shape=TAMANO_ENTRADA)
    x = base(entrada, training=False)
    x = GlobalAveragePooling2D()(x)

    # ÚNICO cambio arquitectónico respecto a la prueba 02: penalización L2.
    x = Dense(
        256,
        activation="relu",
        kernel_regularizer=l2(COEFICIENTE_L2),
    )(x)
    x = Dropout(TASA_DROPOUT)(x)
    salida = Dense(2, activation="softmax")(x)

    modelo = Model(inputs=entrada, outputs=salida)
    modelo.compile(
        optimizer=Adam(learning_rate=TASA_APRENDIZAJE),
        loss="sparse_categorical_crossentropy",
        metrics=[
            SparseCategoricalAccuracy(name="accuracy"),
            # Pérdida de clasificación SIN término L2.
            SparseCategoricalCrossentropy(name="cross_entropy"),
        ],
    )
    return modelo


if __name__ == "__main__":
    modelo = crear_modelo_mobilenet()
    modelo.summary()
    print("\nMobileNetV2 - Prueba 03 (L2 = 0.0001) creada correctamente.")
