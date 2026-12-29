"""VGG19, prueba 04: misma arquitectura de la prueba 03 (GAP).
La variable de estudio es la semilla de inicializacion del entrenamiento.
"""
from keras.applications import VGG19
from keras.models import Model
from keras.layers import GlobalAveragePooling2D, BatchNormalization, Dense, Dropout
from keras.optimizers import Adam

TAMANO_ENTRADA = (150, 150, 3)
TASA_APRENDIZAJE = 0.00005


def crear_modelo():
    base_model = VGG19(weights="imagenet", include_top=False, input_shape=TAMANO_ENTRADA)
    for capa in base_model.layers[:19]:
        capa.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation="relu")(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.2)(x)
    salida = Dense(2, activation="softmax")(x)
    modelo = Model(inputs=base_model.input, outputs=salida)
    modelo.compile(
        optimizer=Adam(learning_rate=TASA_APRENDIZAJE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


if __name__ == "__main__":
    crear_modelo().summary()
