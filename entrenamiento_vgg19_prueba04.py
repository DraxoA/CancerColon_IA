"""Prueba 04 VGG19: reproducibilidad de la arquitectura GAP con semillas 42, 123 y 2026.

REQUISITOS: modelo_vgg19_prueba04.py y preparar_datos.py en la misma carpeta.
Mantiene la misma particion train/val en las tres ejecuciones: carga una sola vez
preparar_datos.py. No usa CC ni modifica checkpoints de las pruebas previas.

Genera un checkpoint, historial, perdidas comparables y dos graficas POR semilla,
ademas de comparacion_prueba04.json y una grafica conjunta de validacion.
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
from keras import backend as K
from keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from keras.models import load_model

from modelo_vgg19_prueba04 import crear_modelo

BASE_DIR = Path(__file__).resolve().parent
RESULTADOS = BASE_DIR / "resultados" / "vgg19_prueba04_repeticiones_gap"
MODELOS = BASE_DIR / "modelos"
RESULTADOS.mkdir(parents=True, exist_ok=True)
MODELOS.mkdir(parents=True, exist_ok=True)
SEMILLAS = [42, 123, 2026]
BATCH_SIZE = 8
EPOCAS_MAXIMAS = 20


def guardar_json(ruta, contenido):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(contenido, f, indent=4, ensure_ascii=False)


# El archivo original preparar_datos.py define la particion de datos.
# No cambiarlo entre semillas: interesa evaluar inicializacion/orden, no
# mezclar diferencias producidas por distintas particiones.
script_datos = BASE_DIR / "preparar_datos.py"
if not script_datos.is_file():
    raise FileNotFoundError(f"Falta {script_datos}. Coloca este script junto al original preparar_datos.py")
print("Cargando particiones una sola vez desde preparar_datos.py...")
# Mantener una semilla fija para la preparacion de los datos.
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
datos = runpy.run_path(str(script_datos))
x_train, y_train = datos["x_train"], datos["y_train"]
x_val, y_val = datos["x_val"], datos["y_val"]
print(f"Entrenamiento: {len(x_train)} | Validacion: {len(x_val)}")
print("IMPORTANTE: conjunto CC excluido de esta seleccion.")


class MedidasComparables(Callback):
    def __init__(self, ruta):
        super().__init__()
        self.ruta = ruta
        self.registros = []

    def on_epoch_end(self, epoch, logs=None):
        # evaluate trabaja en modo inferencia: Dropout desactivado, BatchNorm fijo.
        tr_loss, tr_acc = self.model.evaluate(x_train, y_train, batch_size=BATCH_SIZE, verbose=0)
        va_loss, va_acc = self.model.evaluate(x_val, y_val, batch_size=BATCH_SIZE, verbose=0)
        registro = {
            "epoca": epoch + 1,
            "train_cross_entropy_inferencia": float(tr_loss),
            "val_cross_entropy_inferencia": float(va_loss),
            "train_accuracy_inferencia": float(tr_acc),
            "val_accuracy_inferencia": float(va_acc),
        }
        self.registros.append(registro)
        guardar_json(self.ruta, self.registros)
        print(f"\n[Comparable {epoch + 1}] CE train={tr_loss:.6f} | CE val={va_loss:.6f}")


def graficar(registros, historial, carpeta, semilla):
    e = list(range(1, len(historial["loss"]) + 1))
    plt.figure(figsize=(10, 5.5))
    plt.plot(e, historial["loss"], "o-", label="Entrenamiento (fit)")
    plt.plot(e, historial["val_loss"], "s-", label="Validacion (fit)")
    plt.xlabel("Epocas")
    plt.ylabel("Entropia cruzada")
    plt.title(f"VGG19 - Prueba 04 - Seed {semilla} - Perdida fit")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(carpeta / "grafica_perdida_prueba04.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5.5))
    plt.plot([r["epoca"] for r in registros], [r["train_cross_entropy_inferencia"] for r in registros], "o-", label="Entrenamiento (inferencia)")
    plt.plot([r["epoca"] for r in registros], [r["val_cross_entropy_inferencia"] for r in registros], "s-", label="Validacion (inferencia)")
    plt.xlabel("Epocas")
    plt.ylabel("Entropia cruzada, sin Dropout activo")
    plt.title(f"VGG19 - Prueba 04 - Seed {semilla} - Perdida comparable")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(carpeta / "grafica_perdida_comparable_prueba04.png", dpi=160)
    plt.close()


resumenes = []
for semilla in SEMILLAS:
    print("\n" + "=" * 60)
    print(f"PRUEBA 04: SEMILLA {semilla}")
    print("=" * 60)
    K.clear_session()
    random.seed(semilla)
    np.random.seed(semilla)
    tf.random.set_seed(semilla)
    # Reproducibilidad razonable; los resultados pueden diferir por operaciones
    # no deterministas del entorno. No habilitar determinismo global aqui.
    carpeta = RESULTADOS / f"semilla_{semilla}"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_modelo = MODELOS / f"vgg19_prueba04_gap_seed{semilla}.keras"
    modelo = crear_modelo()
    seguimiento = MedidasComparables(carpeta / "perdidas_comparables_por_epoca.json")
    callbacks = [
        seguimiento,
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(filepath=str(ruta_modelo), monitor="val_loss", save_best_only=True, verbose=1),
    ]
    inicio = time.time()
    historia = modelo.fit(
        x_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCAS_MAXIMAS,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1,
        shuffle=True,
    ).history
    duracion = time.time() - inicio
    guardar_json(carpeta / "historial.json", historia)
    mejor_epoca = int(np.argmin(historia["val_loss"]) + 1)
    mejor_modelo = load_model(str(ruta_modelo))
    loss_tr, acc_tr = mejor_modelo.evaluate(x_train, y_train, batch_size=BATCH_SIZE, verbose=0)
    loss_va, acc_va = mejor_modelo.evaluate(x_val, y_val, batch_size=BATCH_SIZE, verbose=0)
    resumen = {
        "prueba": "VGG19 - Prueba 04 - repeticion GAP",
        "semilla": semilla,
        "configuracion": "GAP, LR=0.00005, Dropout=0.2, Dense 512/256, primeras 19 capas congeladas",
        "epocas_ejecutadas": len(historia["loss"]),
        "epoca_mejor_val_loss": mejor_epoca,
        "mejor_val_loss_fit": float(min(historia["val_loss"])),
        "cross_entropy_entrenamiento_modo_inferencia": float(loss_tr),
        "cross_entropy_validacion_modo_inferencia": float(loss_va),
        "brecha_val_menos_train": float(loss_va - loss_tr),
        "accuracy_entrenamiento_modo_inferencia": float(acc_tr),
        "accuracy_validacion_modo_inferencia": float(acc_va),
        "tiempo_segundos_incluye_evaluaciones_por_epoca": float(duracion),
        "modelo_guardado": str(ruta_modelo),
        "nota": "Misma particion train/val para las tres semillas. CC no usado. Evaluaciones extra influyen en el tiempo.",
    }
    guardar_json(carpeta / "resumen_prueba.json", resumen)
    graficar(seguimiento.registros, historia, carpeta, semilla)
    resumenes.append(resumen)
    guardar_json(RESULTADOS / "comparacion_prueba04.json", resumenes)
    print(f"Semilla {semilla}: mejor val_loss={resumen['mejor_val_loss_fit']:.6f}; epoca {mejor_epoca}")
    del mejor_modelo, modelo

# Comparacion consolidada de las tres ejecuciones, sin usar CC.
mejores = [r["mejor_val_loss_fit"] for r in resumenes]
comparacion = {
    "resultados_por_semilla": resumenes,
    "promedio_mejor_val_loss": float(np.mean(mejores)),
    "desviacion_estandar_poblacional_mejor_val_loss": float(np.std(mejores, ddof=0)),
    "min_mejor_val_loss": float(np.min(mejores)),
    "max_mejor_val_loss": float(np.max(mejores)),
    "nota": "Tres semillas con particion fija: estimacion preliminar, no validacion externa ni independencia por paciente.",
}
guardar_json(RESULTADOS / "resumen_consolidado.json", comparacion)
plt.figure(figsize=(9, 5))
plt.bar([str(s) for s in SEMILLAS], mejores)
plt.xlabel("Semilla")
plt.ylabel("Mejor perdida de validacion")
plt.title("VGG19 GAP - Repeticiones de la prueba 04")
plt.grid(axis="y", alpha=.3)
plt.tight_layout()
plt.savefig(RESULTADOS / "comparacion_perdida_validacion_prueba04.png", dpi=160)
plt.close()
print("\nPRUEBA 04 TERMINADA")
print(f"Promedio mejor val_loss: {comparacion['promedio_mejor_val_loss']:.6f}")
print(f"Desviacion estandar: {comparacion['desviacion_estandar_poblacional_mejor_val_loss']:.6f}")
print(f"Resultados: {RESULTADOS}")
