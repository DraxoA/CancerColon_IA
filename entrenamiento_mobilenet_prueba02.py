
from pathlib import Path
import time
import json
import random

import cv2
import numpy as np
import tensorflow as tf

from keras.applications.mobilenet_v2 import preprocess_input
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split

from modelo_mobilenet_prueba02 import crear_modelo_mobilenet

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "dataset"

MODELOS = BASE_DIR / "modelos"
MODELOS.mkdir(exist_ok=True)

RESULTADOS = BASE_DIR / "resultados" / "mobilenetv2_prueba02_lr00005"
RESULTADOS.mkdir(parents=True, exist_ok=True)

RUTA_MODELO = MODELOS / "mobilenetv2_prueba02_lr00005.keras"
RUTA_HISTORIAL = RESULTADOS / "historial.json"

CATEGORIAS = {
    "POLY": 0,
    "NORM": 1
}

# ==========================================
# 2. CARGAR IMÁGENES
# ==========================================

def cargar_imagenes():

    imagenes = []
    etiquetas = []

    for categoria, etiqueta in CATEGORIAS.items():

        ruta = DATASET / "train" / categoria
        archivos = sorted(ruta.glob("*.jpg"))

        print(
            f"Cargando {categoria}: {len(archivos)} imágenes"
        )

        for archivo in archivos:

            imagen = cv2.imread(str(archivo))

            if imagen is None:
                raise ValueError(
                    f"No se pudo leer: {archivo}"
                )

            imagen = cv2.cvtColor(
                imagen,
                cv2.COLOR_BGR2RGB
            )

            imagen = cv2.resize(
                imagen,
                (150, 150)
            )

            imagenes.append(imagen)
            etiquetas.append(etiqueta)

    X = np.asarray(imagenes, dtype=np.float32)
    Y = np.asarray(etiquetas, dtype=np.int32)

    # Preprocesamiento de MobileNetV2
    X = preprocess_input(X)

    return X, Y


# ==========================================
# 3. PREPARAR ENTRENAMIENTO Y VALIDACIÓN
# ==========================================

print("\nPreparando imágenes...")

X, Y = cargar_imagenes()

x_train, x_val, y_train, y_val = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42,
    stratify=Y
)

print("\nEntrenamiento:", len(x_train))
print("Validación:", len(x_val))

print("POLY entrenamiento:", np.sum(y_train == 0))
print("NORM entrenamiento:", np.sum(y_train == 1))

print("POLY validación:", np.sum(y_val == 0))
print("NORM validación:", np.sum(y_val == 1))

# ==========================================
# 4. CONSTRUIR MODELO
# ==========================================

print("\nConstruyendo MobileNetV2...")

modelo = crear_modelo_mobilenet()

# ==========================================
# 5. CONFIGURAR CALLBACKS
# ==========================================

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        filepath=str(RUTA_MODELO),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# ==========================================
# 6. ENTRENAMIENTO
# ==========================================

print("\nIniciando entrenamiento MobileNetV2...")

inicio = time.time()

historial = modelo.fit(
    x_train,
    y_train,
    batch_size=8,
    epochs=20,
    validation_data=(x_val, y_val),
    callbacks=callbacks,
    verbose=1
)

tiempo_total = time.time() - inicio

# ==========================================
# 7. GUARDAR RESULTADOS
# ==========================================

with open(
    RUTA_HISTORIAL,
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(
        historial.history,
        archivo,
        indent=4
    )

print("\nENTRENAMIENTO MOBILENETV2 FINALIZADO")
print("=" * 45)

print(f"Tiempo: {tiempo_total:.2f} segundos")

print(
    "Épocas ejecutadas:",
    len(historial.history["loss"])
)

print(
    "Mejor val_accuracy:",
    max(historial.history["val_accuracy"])
)

print(
    "Mejor val_loss:",
    min(historial.history["val_loss"])
)

print(f"Modelo guardado: {RUTA_MODELO}")
print(f"Historial guardado: {RUTA_HISTORIAL}")

# ==========================================
# 8. COMPROBACIÓN EN MODO INFERENCIA
# ==========================================
# Estas pérdidas son directamente comparables: en ambos casos Dropout está
# desactivado. Los valores loss registrados por fit durante entrenamiento
# no son exactamente equivalentes a val_loss por el uso de Dropout.
from keras.models import load_model
import matplotlib.pyplot as plt

mejor_modelo = load_model(str(RUTA_MODELO))
loss_train_eval, acc_train_eval = mejor_modelo.evaluate(
    x_train, y_train, batch_size=8, verbose=0
)
loss_val_eval, acc_val_eval = mejor_modelo.evaluate(
    x_val, y_val, batch_size=8, verbose=0
)

resumen = {
    "prueba": "MobileNetV2 - Prueba 02 - LR 0.00005",
    "dropout": 0.2,
    "learning_rate": 0.00005,
    "batch_size": 8,
    "epocas_ejecutadas": len(historial.history["loss"]),
    "epoca_mejor_val_loss": int(np.argmin(historial.history["val_loss"]) + 1),
    "mejor_val_loss_fit": float(min(historial.history["val_loss"])),
    "tiempo_segundos": round(tiempo_total, 2),
    "loss_entrenamiento_modo_inferencia": float(loss_train_eval),
    "loss_validacion_modo_inferencia": float(loss_val_eval),
    "accuracy_entrenamiento_modo_inferencia": float(acc_train_eval),
    "accuracy_validacion_modo_inferencia": float(acc_val_eval),
}
with open(RESULTADOS / "resumen_prueba.json", "w", encoding="utf-8") as f:
    json.dump(resumen, f, indent=4, ensure_ascii=False)

plt.figure(figsize=(9, 5))
plt.plot(range(1, len(historial.history["loss"]) + 1), historial.history["loss"], marker="o", label="Entrenamiento (fit)")
plt.plot(range(1, len(historial.history["val_loss"]) + 1), historial.history["val_loss"], marker="s", label="Validación")
plt.xlabel("Épocas")
plt.ylabel("Pérdida")
plt.title("MobileNetV2 - Prueba 02 - Learning rate 0.00005")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTADOS / "grafica_perdida_prueba02.png", dpi=170)
plt.close()

print("\nPRUEBA 02 - COMPARACIÓN EN MODO INFERENCIA")
print(f"Loss train: {loss_train_eval:.6f} | Loss val: {loss_val_eval:.6f}")
print(f"Accuracy train: {acc_train_eval:.4%} | Accuracy val: {acc_val_eval:.4%}")
print(f"Gráfica: {RESULTADOS / 'grafica_perdida_prueba02.png'}")
print(f"Resumen: {RESULTADOS / 'resumen_prueba.json'}")
