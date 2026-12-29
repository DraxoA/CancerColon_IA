"""MobileNetV2 prueba 05 - sensibilidad por exclusion de UNA muestra de validacion.

La imagen NORM/train_normal_ (103).jpg DEBE estar presente en dataset/train/NORM.
Se reconstruye el split original ANTES de filtrar. SOLO se elimina de la
validacion secundaria, NO del entrenamiento ni del disco. Se evalua tanto la
validacion original (320) como la filtrada (319) en cada epoca. CC no se usa.

Esta prueba NO demuestra mejora independiente de generalizacion: la muestra se
eligio porque genero un error en los experimentos previos de VGG19.
"""
from pathlib import Path
import csv
import json
import random
import time
import hashlib

import cv2
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from keras.applications.mobilenet_v2 import preprocess_input
from keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from keras.models import load_model
from sklearn.model_selection import train_test_split
from modelo_mobilenet_prueba05 import crear_modelo_mobilenet

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "dataset" / "train"
TARGET = DATASET / "NORM" / "train_normal_ (103).jpg"
SALIDA = BASE_DIR / "resultados" / "mobilenetv2_prueba05_sensibilidad_sin_muestra"
MODELO_SALIDA = BASE_DIR / "modelos" / "mobilenetv2_prueba05_lr00005_sin_muestra_val.keras"
MODELO_REFERENCIA = BASE_DIR / "modelos" / "mobilenetv2_prueba02_lr00005.keras"
BATCH = 8
SEMILLA = 42
NUM_EPOCAS = 20
CLASES = {"POLY": 0, "NORM": 1}


def guardar_json(nombre, objeto):
    (SALIDA / nombre).write_text(json.dumps(objeto, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluar(modelo, X, y):
    perdida, exactitud = modelo.evaluate(X, y, batch_size=BATCH, verbose=0)
    return {"loss": float(perdida), "accuracy": float(exactitud), "n": int(len(y))}


def figura(e, serie1, serie2, nombre1, nombre2, titulo, archivo):
    plt.figure(figsize=(10, 5.5))
    plt.plot(e, serie1, "o-", label=nombre1)
    plt.plot(e, serie2, "s-", label=nombre2)
    plt.title(titulo)
    plt.xlabel("Epocas")
    plt.ylabel("Entropia cruzada")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(SALIDA / archivo, dpi=170)
    plt.close()


def cargar_original():
    if not TARGET.is_file():
        raise FileNotFoundError(
            "Falta dataset/train/NORM/train_normal_ (103).jpg. "
            "Restaurala TEMPORALMENTE antes de ejecutar; no se borrara. "
            "El split no debe cambiar respecto de la prueba 02.")
    imagenes, etiquetas, rutas = [], [], []
    for categoria, etiqueta in CLASES.items():
        carpeta = DATASET / categoria
        archivos = sorted(carpeta.glob("*.jpg"))
        if len(archivos) != 800:
            raise RuntimeError(
                f"Se esperaban 800 imagenes de {categoria} y se encontraron {len(archivos)}. "
                "Verifica/restaura el dataset original; no se modificaran particiones.")
        for archivo in archivos:
            bgr = cv2.imread(str(archivo))
            if bgr is None:
                raise RuntimeError(f"No se pudo leer {archivo}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (150, 150))
            imagenes.append(rgb)
            etiquetas.append(etiqueta)
            rutas.append(archivo.resolve())
    X = preprocess_input(np.asarray(imagenes, dtype=np.float32))
    Y = np.asarray(etiquetas, dtype=np.int32)
    rutas = np.asarray(rutas, dtype=object)
    ids_train, ids_val = train_test_split(
        np.arange(len(Y)), test_size=0.20, random_state=42, stratify=Y)
    if len(ids_train) != 1280 or len(ids_val) != 320:
        raise RuntimeError("La particion no coincide con la original (1280 / 320)")
    posiciones = np.flatnonzero(rutas[ids_val] == TARGET.resolve())
    if len(posiciones) != 1:
        raise RuntimeError(
            "La imagen objetivo NO aparece una unica vez en validacion de MobileNetV2. "
            "No se excluira otra imagen: comprueba que sea la misma particion "
            "usada en la prueba 02.")
    indice_en_val = int(posiciones[0])
    if int(Y[ids_val[indice_en_val]]) != CLASES["NORM"]:
        raise RuntimeError("La imagen objetivo no tiene etiqueta NORM")
    print("\nImagen verificada en validacion MobileNetV2, indice:", indice_en_val)
    return (X[ids_train], Y[ids_train], X[ids_val], Y[ids_val],
            indice_en_val, rutas[ids_val])


class RegistroComparable(Callback):
    def __init__(self, x_train, y_train, x_original, y_original, x_filtrada, y_filtrada):
        super().__init__()
        self.xt, self.yt = x_train, y_train
        self.xo, self.yo = x_original, y_original
        self.xf, self.yf = x_filtrada, y_filtrada
        self.filas = []

    def on_epoch_end(self, epoch, logs=None):
        tr = evaluar(self.model, self.xt, self.yt)
        original = evaluar(self.model, self.xo, self.yo)
        filtrada = evaluar(self.model, self.xf, self.yf)
        self.filas.append({
            "epoca": epoch + 1,
            "train_loss_inferencia": tr["loss"],
            "val_original_loss_inferencia": original["loss"],
            "val_filtrada_loss_inferencia": filtrada["loss"],
            "train_accuracy_inferencia": tr["accuracy"],
            "val_original_accuracy_inferencia": original["accuracy"],
            "val_filtrada_accuracy_inferencia": filtrada["accuracy"],
        })
        guardar_json("perdidas_comparables_por_epoca.json", self.filas)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    MODELO_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    tf.random.set_seed(SEMILLA)

    x_train, y_train, x_val, y_val, indice, rutas_val = cargar_original()
    mascara = np.ones(len(y_val), dtype=bool)
    mascara[indice] = False
    x_filtrada, y_filtrada = x_val[mascara], y_val[mascara]
    assert len(y_filtrada) == 319 and len(y_train) == 1280
    guardar_json("particion_y_exclusion.json", {
        "semilla_split": 42,
        "n_train": int(len(y_train)),
        "n_val_original": int(len(y_val)),
        "n_val_filtrada": int(len(y_filtrada)),
        "clase_excluida": "NORM",
        "archivo_excluido": str(rutas_val[indice]),
        "indice_en_validacion_mobilenet": indice,
        "sha256_archivo_original": hashlib.sha256(TARGET.read_bytes()).hexdigest(),
        "advertencia": "Exclusion posterior al hallazgo de un error; validacion filtrada exploratoria."
    })

    referencia = None
    if MODELO_REFERENCIA.exists():
        print("\nEvaluando modelo ya entrenado de la prueba 02...")
        original = load_model(MODELO_REFERENCIA)
        referencia = {
            "modelo": str(MODELO_REFERENCIA),
            "validacion_original_320": evaluar(original, x_val, y_val),
            "validacion_filtrada_319": evaluar(original, x_filtrada, y_filtrada),
            "prediccion_imagen_excluida": {
                "prob_POLY": float(original.predict(x_val[indice:indice+1], verbose=0)[0, 0]),
                "prob_NORM": float(original.predict(x_val[indice:indice+1], verbose=0)[0, 1]),
            }
        }
        guardar_json("comparacion_modelo_referencia.json", referencia)
        del original
        tf.keras.backend.clear_session()
    else:
        print("\nAviso: no existe el checkpoint de prueba 02. Se hara el nuevo entrenamiento.")

    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    tf.random.set_seed(SEMILLA)
    modelo = crear_modelo_mobilenet()
    seguimiento = RegistroComparable(x_train, y_train, x_val, y_val, x_filtrada, y_filtrada)
    callbacks = [
        seguimiento,
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(str(MODELO_SALIDA), monitor="val_loss", save_best_only=True, verbose=1)
    ]
    print("\nEntrenando MobileNetV2: train intacto, validacion filtrada (319).")
    inicio = time.time()
    h = modelo.fit(x_train, y_train, batch_size=BATCH, epochs=NUM_EPOCAS,
                   validation_data=(x_filtrada, y_filtrada), callbacks=callbacks,
                   shuffle=True, verbose=1).history
    tiempo = time.time() - inicio
    guardar_json("historial.json", h)
    mejor = load_model(MODELO_SALIDA)
    pred = mejor.predict(x_val[indice:indice + 1], verbose=0)[0]
    resumen = {
        "prueba": "MobileNetV2 - prueba 05 - sensibilidad sin muestra de validacion",
        "configuracion": {"learning_rate": 0.00005, "dropout": 0.2, "dense": 256,
                          "l2": 0.0, "base_congelada": True, "batch_size": BATCH,
                          "semilla": SEMILLA},
        "n_train": len(y_train), "n_val_original": len(y_val),
        "n_val_filtrada": len(y_filtrada),
        "epocas_ejecutadas": len(h["loss"]),
        "mejor_epoca_validacion_filtrada": int(np.argmin(h["val_loss"]) + 1),
        "mejor_val_loss_filtrada_fit": float(np.min(h["val_loss"])),
        "mejor_checkpoint_entrenamiento": evaluar(mejor, x_train, y_train),
        "mejor_checkpoint_validacion_original": evaluar(mejor, x_val, y_val),
        "mejor_checkpoint_validacion_filtrada": evaluar(mejor, x_filtrada, y_filtrada),
        "prediccion_imagen_excluida": {
            "etiqueta_real": "NORM",
            "prob_POLY": float(pred[0]), "prob_NORM": float(pred[1]),
            "predicha": "POLY" if int(np.argmax(pred)) == 0 else "NORM"
        },
        "tiempo_segundos_incluye_evaluaciones_por_epoca": round(tiempo, 2),
        "modelo_guardado": str(MODELO_SALIDA),
        "advertencia": "No se cambio train ni se uso CC. La validacion filtrada no es independiente: "
                       "la imagen se escogio tras revisar errores de VGG19. "
                       "Comparar tambien los mismos modelos sobre la validacion ORIGINAL."
    }
    guardar_json("resumen_prueba.json", resumen)
    if referencia:
        guardar_json("comparacion_referencia_y_nuevo.json", {
            "prueba02": referencia,
            "prueba05": {
                "validacion_original_320": resumen["mejor_checkpoint_validacion_original"],
                "validacion_filtrada_319": resumen["mejor_checkpoint_validacion_filtrada"]
            }
        })
    epocas = list(range(1, len(h["loss"]) + 1))
    figura(epocas, h["loss"], h["val_loss"],
           "Entrenamiento (fit)", "Validacion filtrada (fit)",
           "MobileNetV2 - prueba 05: perdida fit", "grafica_perdida_fit.png")
    filas = seguimiento.filas
    figura(epocas,
           [z["train_loss_inferencia"] for z in filas],
           [z["val_filtrada_loss_inferencia"] for z in filas],
           "Entrenamiento (inferencia)", "Validacion 319 (inferencia)",
           "MobileNetV2 - prueba 05: perdida comparable", "grafica_perdida_comparable.png")
    figura(epocas,
           [z["val_original_loss_inferencia"] for z in filas],
           [z["val_filtrada_loss_inferencia"] for z in filas],
           "Validacion original 320", "Validacion filtrada 319",
           "MobileNetV2 - misma epoca, dos conjuntos de validacion",
           "comparacion_validacion_original_vs_filtrada.png")
    print("\nPRUEBA FINALIZADA")
    print("Carpeta:", SALIDA)
    print("Mejor perdida filtrada:", resumen["mejor_val_loss_filtrada_fit"])
    print("Validacion ORIGINAL del mismo checkpoint:", resumen["mejor_checkpoint_validacion_original"])


if __name__ == "__main__":
    main()
