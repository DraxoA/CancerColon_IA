"""Entrenamiento MobileNetV2 prueba 04: 64 neuronas en la capa Dense.

Uso:
    python entrenamiento_mobilenet_prueba04.py

Colocar junto a modelo_mobilenet_prueba04.py y la carpeta dataset/train/
No modifica los modelos/historiales originales ni utiliza dataset/CC.
"""
from pathlib import Path
import json
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras.applications.mobilenet_v2 import preprocess_input
from keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from keras.models import load_model
from sklearn.model_selection import train_test_split

from modelo_mobilenet_prueba04 import (
    crear_modelo_mobilenet,
    TASA_APRENDIZAJE,
    TASA_DROPOUT,
    UNIDADES_DENSAS,
)

SEED = 42
BATCH_SIZE = 8
EPOCAS = 20
PACIENCIA = 5

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "dataset"
MODELOS = BASE_DIR / "modelos"
RESULTADOS = BASE_DIR / "resultados" / "mobilenetv2_prueba04_dense64_lr00005"
MODELOS.mkdir(parents=True, exist_ok=True)
RESULTADOS.mkdir(parents=True, exist_ok=True)
RUTA_MODELO = MODELOS / "mobilenetv2_prueba04_dense64_lr00005.keras"
CATEGORIAS = {"POLY": 0, "NORM": 1}


def cargar_imagenes():
    imagenes, etiquetas = [], []
    for categoria, etiqueta in CATEGORIAS.items():
        ruta = DATASET / "train" / categoria
        archivos = sorted(ruta.glob("*.jpg"))
        if not archivos:
            raise FileNotFoundError(f"No hay imágenes JPG en {ruta}")
        print(f"Cargando {categoria}: {len(archivos)} imágenes")
        for archivo in archivos:
            imagen = cv2.imread(str(archivo))
            if imagen is None:
                raise ValueError(f"No se pudo leer: {archivo}")
            imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
            imagen = cv2.resize(imagen, (150, 150))
            imagenes.append(imagen)
            etiquetas.append(etiqueta)
    x = preprocess_input(np.asarray(imagenes, dtype=np.float32))
    y = np.asarray(etiquetas, dtype=np.int32)
    return x, y


class SeguimientoComparable(Callback):
    """Mide CE sobre train y val en modo inferencia en cada época.

    Sin L2, `loss` corresponde a entropía cruzada; durante evaluate()
    Dropout queda desactivado. Esto permite comparar las dos curvas de
    cada época bajo el mismo modo de funcionamiento.
    """
    def __init__(self, x_train, y_train, x_val, y_val):
        super().__init__()
        self.x_train, self.y_train = x_train, y_train
        self.x_val, self.y_val = x_val, y_val
        self.registros = []

    def on_epoch_end(self, epoch, logs=None):
        train = self.model.evaluate(
            self.x_train, self.y_train, batch_size=BATCH_SIZE,
            return_dict=True, verbose=0,
        )
        val = self.model.evaluate(
            self.x_val, self.y_val, batch_size=BATCH_SIZE,
            return_dict=True, verbose=0,
        )
        registro = {
            "epoca": epoch + 1,
            "train_cross_entropy_inferencia": float(train["loss"]),
            "val_cross_entropy_inferencia": float(val["loss"]),
            "train_accuracy_inferencia": float(train["accuracy"]),
            "val_accuracy_inferencia": float(val["accuracy"]),
        }
        self.registros.append(registro)
        print(
            f"\n[Época {epoch + 1}] CE comparable: "
            f"train={registro['train_cross_entropy_inferencia']:.6f} | "
            f"val={registro['val_cross_entropy_inferencia']:.6f}"
        )


def main():
    print("\nPreparando imágenes...")
    x, y = cargar_imagenes()
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Entrenamiento: {len(x_train)} | Validación: {len(x_val)}")
    for nombre, etiquetas in (("Entrenamiento", y_train), ("Validación", y_val)):
        print(f"{nombre}: POLY={np.sum(etiquetas == 0)} | NORM={np.sum(etiquetas == 1)}")

    modelo = crear_modelo_mobilenet()
    seguimiento = SeguimientoComparable(x_train, y_train, x_val, y_val)
    callbacks = [
        seguimiento,
        EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True),
        ModelCheckpoint(
            filepath=str(RUTA_MODELO), monitor="val_loss",
            save_best_only=True, verbose=1,
        ),
    ]

    print("\nIniciando prueba 04 (Dense 64; LR 0.00005; Dropout 0.2; sin L2)...")
    inicio = time.time()
    historial = modelo.fit(
        x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCAS,
        validation_data=(x_val, y_val), callbacks=callbacks, verbose=1,
    )
    duracion = time.time() - inicio
    epocas = list(range(1, len(historial.history["loss"]) + 1))

    with open(RESULTADOS / "historial.json", "w", encoding="utf-8") as archivo:
        json.dump(historial.history, archivo, indent=4, ensure_ascii=False)
    with open(RESULTADOS / "perdidas_comparables_por_epoca.json", "w", encoding="utf-8") as archivo:
        json.dump(seguimiento.registros, archivo, indent=4, ensure_ascii=False)

    mejor_epoca = int(np.argmin(historial.history["val_loss"]) + 1)
    mejor_modelo = load_model(str(RUTA_MODELO))
    tr = mejor_modelo.evaluate(
        x_train, y_train, batch_size=BATCH_SIZE, return_dict=True, verbose=0
    )
    va = mejor_modelo.evaluate(
        x_val, y_val, batch_size=BATCH_SIZE, return_dict=True, verbose=0
    )
    resumen = {
        "prueba": "MobileNetV2 - Prueba 04 - Dense 64, LR 0.00005, Dropout 0.2, sin L2",
        "semilla": SEED,
        "unidades_capa_densa": UNIDADES_DENSAS,
        "learning_rate": TASA_APRENDIZAJE,
        "dropout": TASA_DROPOUT,
        "coeficiente_l2": 0.0,
        "batch_size": BATCH_SIZE,
        "epocas_ejecutadas": len(epocas),
        "epoca_mejor_val_loss": mejor_epoca,
        "mejor_val_loss_fit": float(min(historial.history["val_loss"])),
        "tiempo_segundos_incluye_evaluaciones_por_epoca": round(duracion, 2),
        "cross_entropy_entrenamiento_modo_inferencia": float(tr["loss"]),
        "cross_entropy_validacion_modo_inferencia": float(va["loss"]),
        "accuracy_entrenamiento_modo_inferencia": float(tr["accuracy"]),
        "accuracy_validacion_modo_inferencia": float(va["accuracy"]),
        "nota": "Se cambió únicamente Dense(256) a Dense(64) respecto a la prueba 02. No se usó el conjunto CC.",
    }
    with open(RESULTADOS / "resumen_prueba.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=4, ensure_ascii=False)

    plt.figure(figsize=(9, 5))
    plt.plot(epocas, historial.history["loss"], "o-", label="Entrenamiento (fit)")
    plt.plot(epocas, historial.history["val_loss"], "s-", label="Validación (fit)")
    plt.xlabel("Épocas")
    plt.ylabel("Entropía cruzada")
    plt.title("MobileNetV2 - Prueba 04 - Dense 64 - Pérdida de fit")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTADOS / "grafica_perdida_prueba04.png", dpi=170)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(
        epocas,
        [r["train_cross_entropy_inferencia"] for r in seguimiento.registros],
        "o-", label="Entrenamiento (inferencia)",
    )
    plt.plot(
        epocas,
        [r["val_cross_entropy_inferencia"] for r in seguimiento.registros],
        "s-", label="Validación (inferencia)",
    )
    plt.xlabel("Épocas")
    plt.ylabel("Entropía cruzada (sin Dropout ni L2)")
    plt.title("MobileNetV2 - Prueba 04 - Pérdida comparable")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTADOS / "grafica_perdida_comparable_prueba04.png", dpi=170)
    plt.close()

    print("\nPRUEBA 04 FINALIZADA")
    print(f"Mejor época: {mejor_epoca} | Épocas ejecutadas: {len(epocas)}")
    print(f"CE entrenamiento (inferencia): {tr['loss']:.6f}")
    print(f"CE validación (inferencia):    {va['loss']:.6f}")
    print(f"Exactitud validación: {va['accuracy']:.4%}")
    print(f"Tiempo total, incluidas evaluaciones por época: {duracion:.2f} s")
    print(f"Modelo: {RUTA_MODELO}")
    print(f"Resultados: {RESULTADOS}")


if __name__ == "__main__":
    main()
