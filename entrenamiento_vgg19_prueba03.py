"""Prueba 03 VGG19: cambio unico frente a prueba 01: GlobalAveragePooling2D sustituye Flatten.

Requiere el archivo original preparar_datos.py en esta misma carpeta.
No utiliza el conjunto CC. No sobreescribe los modelos o historiales originales.
"""
from pathlib import Path
import json
import random
import runpy
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from keras.models import load_model

from modelo_vgg19_prueba03 import crear_modelo

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
CARPETA_MODELOS = BASE_DIR / "modelos"
CARPETA_MODELOS.mkdir(exist_ok=True)
CARPETA_RESULTADOS = BASE_DIR / "resultados" / "vgg19_prueba03_gap_lr00005"
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
RUTA_MODELO = CARPETA_MODELOS / "vgg19_prueba03_gap_lr00005.keras"
RUTA_HISTORIAL = CARPETA_RESULTADOS / "historial.json"
RUTA_PERDIDAS = CARPETA_RESULTADOS / "perdidas_comparables_por_epoca.json"
RUTA_RESUMEN = CARPETA_RESULTADOS / "resumen_prueba.json"


def guardar_json(ruta, datos):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=4)


print("\nPreparando imagenes con preparar_datos.py (igual que el original)...")
datos = runpy.run_path(str(BASE_DIR / "preparar_datos.py"))
x_train, y_train = datos["x_train"], datos["y_train"]
x_val, y_val = datos["x_val"], datos["y_val"]
print(f"Entrenamiento: {len(x_train)} imagenes; validacion: {len(x_val)} imagenes")
print("Construyendo VGG19 para la prueba 03...")
modelo = crear_modelo()


class PerdidaComparable(Callback):
    """Evalua ambos conjuntos despues de cada epoca en modo inferencia.

    Esto desactiva Dropout y el comportamiento de entrenamiento de BatchNorm.
    Como no usamos L2, loss es entropia cruzada en ambos conjuntos.
    """
    def __init__(self):
        super().__init__()
        self.registros = []

    def on_epoch_end(self, epoch, logs=None):
        train_loss, train_acc = self.model.evaluate(
            x_train, y_train, batch_size=8, verbose=0
        )
        val_loss, val_acc = self.model.evaluate(
            x_val, y_val, batch_size=8, verbose=0
        )
        registro = {
            "epoca": int(epoch + 1),
            "train_cross_entropy_inferencia": float(train_loss),
            "val_cross_entropy_inferencia": float(val_loss),
            "train_accuracy_inferencia": float(train_acc),
            "val_accuracy_inferencia": float(val_acc),
        }
        self.registros.append(registro)
        guardar_json(RUTA_PERDIDAS, self.registros)
        print(f"\n  [Comparable epoca {epoch+1}] train CE={train_loss:.6f}; val CE={val_loss:.6f}")


seguimiento = PerdidaComparable()
callbacks = [
    # Se registra la evaluacion antes de decidir detener, sin modificar logs.
    seguimiento,
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ModelCheckpoint(
        filepath=str(RUTA_MODELO), monitor="val_loss",
        save_best_only=True, verbose=1,
    ),
]

print("\nIniciando prueba 03 de VGG19...")
inicio = time.time()
historial = modelo.fit(
    x_train, y_train,
    batch_size=8,
    epochs=20,
    validation_data=(x_val, y_val),
    callbacks=callbacks,
    verbose=1,
)
tiempo_total = time.time() - inicio

guardar_json(RUTA_HISTORIAL, historial.history)

# El archivo guardado por ModelCheckpoint es el mejor segun val_loss.
# Cargarlo permite garantizar que el resumen refleja ese checkpoint.
mejor_modelo = load_model(str(RUTA_MODELO))
train_loss, train_acc = mejor_modelo.evaluate(x_train, y_train, batch_size=8, verbose=0)
val_loss, val_acc = mejor_modelo.evaluate(x_val, y_val, batch_size=8, verbose=0)
mejor_epoca = int(np.argmin(historial.history["val_loss"]) + 1)
resumen = {
    "prueba": "VGG19 - Prueba 03 - GAP, learning rate 0.00005",
    "semilla": SEED,
    "learning_rate": 0.00005,
    "dropout": 0.2,
    "batch_size": 8,
    "epocas_maximas": 20,
    "epocas_ejecutadas": len(historial.history["loss"]),
    "epoca_mejor_val_loss": mejor_epoca,
    "mejor_val_loss_fit": float(min(historial.history["val_loss"])),
    "tiempo_segundos_incluye_evaluaciones_por_epoca": float(tiempo_total),
    "cross_entropy_entrenamiento_modo_inferencia": float(train_loss),
    "cross_entropy_validacion_modo_inferencia": float(val_loss),
    "accuracy_entrenamiento_modo_inferencia": float(train_acc),
    "accuracy_validacion_modo_inferencia": float(val_acc),
    "pooling": "GlobalAveragePooling2D",
    "capas_base_congeladas": 19,
    "nota": "Respecto a VGG19 prueba 01 solo se reemplazo Flatten por GlobalAveragePooling2D. La medicion por epoca incluye evaluaciones extra. No se ha usado CC.",
}
guardar_json(RUTA_RESUMEN, resumen)

plt.figure(figsize=(10, 5.5))
plt.plot(range(1, len(historial.history["loss"]) + 1), historial.history["loss"], "o-", label="Entrenamiento (fit)")
plt.plot(range(1, len(historial.history["val_loss"]) + 1), historial.history["val_loss"], "s-", label="Validacion (fit)")
plt.title("VGG19 - Prueba 03 - LR 0.00005 - Perdida fit")
plt.xlabel("Epocas")
plt.ylabel("Entropia cruzada")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(CARPETA_RESULTADOS / "grafica_perdida_prueba03.png", dpi=160)
plt.close()

registros = seguimiento.registros
plt.figure(figsize=(10, 5.5))
plt.plot([r["epoca"] for r in registros], [r["train_cross_entropy_inferencia"] for r in registros], "o-", label="Entrenamiento (inferencia)")
plt.plot([r["epoca"] for r in registros], [r["val_cross_entropy_inferencia"] for r in registros], "s-", label="Validacion (inferencia)")
plt.title("VGG19 - Prueba 03 - Perdida comparable")
plt.xlabel("Epocas")
plt.ylabel("Entropia cruzada, sin Dropout activo")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(CARPETA_RESULTADOS / "grafica_perdida_comparable_prueba03.png", dpi=160)
plt.close()

print("\nPRUEBA 03 VGG19 FINALIZADA")
print(f"Mejor epoca: {mejor_epoca} | Mejor val_loss: {resumen['mejor_val_loss_fit']:.6f}")
print(f"Loss comparable: train={train_loss:.6f}; val={val_loss:.6f}")
print(f"Modelo: {RUTA_MODELO}")
print(f"Resultados: {CARPETA_RESULTADOS}")
