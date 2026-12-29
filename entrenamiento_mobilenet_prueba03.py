"""Entrenamiento aislado de MobileNetV2, prueba 03: L2 = 0.0001.

Ejecutar desde la carpeta principal del proyecto:
    python entrenamiento_mobilenet_prueba03.py

Requiere:
    modelo_mobilenet_prueba03.py
    dataset/train/POLY/*.jpg
    dataset/train/NORM/*.jpg

No utiliza ni modifica el conjunto CC de evaluación final.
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

from modelo_mobilenet_prueba03 import (
    crear_modelo_mobilenet,
    TASA_APRENDIZAJE,
    TASA_DROPOUT,
    COEFICIENTE_L2,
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
MODELOS.mkdir(exist_ok=True)
RESULTADOS = BASE_DIR / "resultados" / "mobilenetv2_prueba03_lr00005_l2_0001"
RESULTADOS.mkdir(parents=True, exist_ok=True)
RUTA_MODELO = MODELOS / "mobilenetv2_prueba03_lr00005_l2_0001.keras"
RUTA_HISTORIAL = RESULTADOS / "historial.json"
CATEGORIAS = {"POLY": 0, "NORM": 1}


def cargar_imagenes():
    imagenes, etiquetas = [], []
    for categoria, etiqueta in CATEGORIAS.items():
        ruta = DATASET / "train" / categoria
        archivos = sorted(ruta.glob("*.jpg"))
        if not archivos:
            raise FileNotFoundError(f"No hay imágenes JPG en: {ruta}")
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


class PerdidasComparables(Callback):
    """Mide pérdida total y CE sin L2 en modo inferencia, en ambas particiones.

    Dropout queda desactivado al evaluar. Las métricas se recogen al final
    de cada época, antes de que EarlyStopping restaure los mejores pesos.
    """
    def __init__(self, x_train, y_train, x_val, y_val):
        super().__init__()
        self.x_train, self.y_train = x_train, y_train
        self.x_val, self.y_val = x_val, y_val
        self.registros = []

    def on_epoch_end(self, epoch, logs=None):
        tr = self.model.evaluate(
            self.x_train, self.y_train, batch_size=BATCH_SIZE,
            return_dict=True, verbose=0,
        )
        va = self.model.evaluate(
            self.x_val, self.y_val, batch_size=BATCH_SIZE,
            return_dict=True, verbose=0,
        )
        fila = {
            "epoca": epoch + 1,
            "train_loss_total_inferencia": float(tr["loss"]),
            "val_loss_total_inferencia": float(va["loss"]),
            "train_cross_entropy_inferencia": float(tr["cross_entropy"]),
            "val_cross_entropy_inferencia": float(va["cross_entropy"]),
            "train_accuracy_inferencia": float(tr["accuracy"]),
            "val_accuracy_inferencia": float(va["accuracy"]),
        }
        self.registros.append(fila)
        print(
            f"\n[Época {epoch + 1}] CE comparable: "
            f"train={fila['train_cross_entropy_inferencia']:.6f} | "
            f"val={fila['val_cross_entropy_inferencia']:.6f}"
        )


print("\nPreparando imágenes...")
X, Y = cargar_imagenes()
x_train, x_val, y_train, y_val = train_test_split(
    X, Y, test_size=0.20, random_state=42, stratify=Y,
)
print(f"Entrenamiento: {len(x_train)} | Validación: {len(x_val)}")
for n, y in (("train", y_train), ("val", y_val)):
    print(f"{n}: POLY={np.sum(y == 0)} | NORM={np.sum(y == 1)}")

modelo = crear_modelo_mobilenet()
seguimiento = PerdidasComparables(x_train, y_train, x_val, y_val)
callbacks = [
    seguimiento,
    EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True),
    ModelCheckpoint(
        filepath=str(RUTA_MODELO), monitor="val_loss",
        save_best_only=True, verbose=1,
    ),
]
print("\nIniciando MobileNetV2 - Prueba 03 (LR 0.00005, Dropout 0.2, L2 0.0001)...")
inicio = time.time()
historial = modelo.fit(
    x_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCAS,
    validation_data=(x_val, y_val),
    callbacks=callbacks,
    verbose=1,
)
tiempo_total = time.time() - inicio

with open(RUTA_HISTORIAL, "w", encoding="utf-8") as f:
    json.dump(historial.history, f, indent=4, ensure_ascii=False)
with open(RESULTADOS / "perdidas_comparables_por_epoca.json", "w", encoding="utf-8") as f:
    json.dump(seguimiento.registros, f, indent=4, ensure_ascii=False)

# Evaluar los pesos guardados en la mejor época (mismo modo inferencia).
mejor_modelo = load_model(str(RUTA_MODELO))
tr = mejor_modelo.evaluate(x_train, y_train, batch_size=BATCH_SIZE, return_dict=True, verbose=0)
va = mejor_modelo.evaluate(x_val, y_val, batch_size=BATCH_SIZE, return_dict=True, verbose=0)
mejor_epoca = int(np.argmin(historial.history["val_loss"]) + 1)
resumen = {
    "prueba": "MobileNetV2 - Prueba 03 - LR 0.00005, Dropout 0.2, L2 0.0001",
    "learning_rate": TASA_APRENDIZAJE,
    "dropout": TASA_DROPOUT,
    "coeficiente_l2": COEFICIENTE_L2,
    "batch_size": BATCH_SIZE,
    "epocas_ejecutadas": len(historial.history["loss"]),
    "epoca_mejor_val_loss": mejor_epoca,
    "mejor_val_loss_total_fit": float(min(historial.history["val_loss"])),
    "mejor_val_cross_entropy_fit": float(min(historial.history["val_cross_entropy"])),
    "tiempo_segundos": round(tiempo_total, 2),
    "loss_entrenamiento_modo_inferencia": float(tr["loss"]),
    "loss_validacion_modo_inferencia": float(va["loss"]),
    "cross_entropy_entrenamiento_modo_inferencia": float(tr["cross_entropy"]),
    "cross_entropy_validacion_modo_inferencia": float(va["cross_entropy"]),
    "accuracy_entrenamiento_modo_inferencia": float(tr["accuracy"]),
    "accuracy_validacion_modo_inferencia": float(va["accuracy"]),
    "nota": "La pérdida total incluye L2. Para comparar con pruebas 01 y 02 usar cross_entropy sin L2. El tiempo incluye evaluaciones de seguimiento adicionales.",
}
with open(RESULTADOS / "resumen_prueba.json", "w", encoding="utf-8") as f:
    json.dump(resumen, f, indent=4, ensure_ascii=False)

epocas = list(range(1, len(historial.history["loss"]) + 1))
plt.figure(figsize=(9, 5))
plt.plot(epocas, historial.history["loss"], "o-", label="Entrenamiento (fit, total con L2)")
plt.plot(epocas, historial.history["val_loss"], "s-", label="Validación (fit, total con L2)")
plt.xlabel("Épocas")
plt.ylabel("Pérdida total (CE + L2)")
plt.title("MobileNetV2 - Prueba 03 - L2 0.0001")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTADOS / "grafica_perdida_prueba03.png", dpi=170)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(epocas, [r["train_cross_entropy_inferencia"] for r in seguimiento.registros], "o-", label="Entrenamiento (inferencia)")
plt.plot(epocas, [r["val_cross_entropy_inferencia"] for r in seguimiento.registros], "s-", label="Validación (inferencia)")
plt.xlabel("Épocas")
plt.ylabel("Entropía cruzada (sin L2)")
plt.title("Prueba 03 - Pérdida comparable sin Dropout ni L2")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTADOS / "grafica_perdida_comparable_prueba03.png", dpi=170)
plt.close()

print("\nENTRENAMIENTO PRUEBA 03 FINALIZADO")
print(f"Mejor época: {mejor_epoca} | Épocas ejecutadas: {len(epocas)}")
print(f"CE sin L2 / entrenamiento: {tr['cross_entropy']:.6f}")
print(f"CE sin L2 / validación:    {va['cross_entropy']:.6f}")
print(f"Pérdida total / validación (incluye L2): {va['loss']:.6f}")
print(f"Exactitud validación: {va['accuracy']:.4%}")
print(f"Tiempo total: {tiempo_total:.2f} segundos (incluye evaluaciones por época)")
print(f"Modelo: {RUTA_MODELO}")
print(f"Resultados: {RESULTADOS}")
