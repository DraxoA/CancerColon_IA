"""Prueba exploratoria VGG19 GAP sin la muestra conflictiva de VALIDACION.

IMPORTANTE: NO borrar la imagen de dataset/train/NORM ANTES de ejecutar.
El script reconstruye las 320 muestras originales, comprueba la huella SHA256
conocida de la muestra 278 y la excluye SOLO de la validacion secundaria.
El conjunto de entrenamiento NO se modifica.

Se generan: comparacion_checkpoints.json (modelos existentes con/sin muestra),
checkpoint nuevo (semilla 123), historial, dos graficas y resumen_prueba.json.
Esto es un analisis de sensibilidad condicionado por inspeccion previa del error,
NO prueba de mejora de generalizacion y NO sustituye la validacion original.
"""
from pathlib import Path
import hashlib
import json
import random
import runpy
import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from keras.models import load_model
from modelo_vgg19_prueba04 import crear_modelo

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'resultados' / 'vgg19_prueba06_sensibilidad_sin_val278'
OUT.mkdir(parents=True, exist_ok=True)
CHECKPOINT = ROOT / 'modelos' / 'vgg19_prueba06_gap_seed123_sin_val278.keras'
CHECKPOINT.parent.mkdir(exist_ok=True)
BATCH = 8
SEMILLA = 123
INDICE = 278
HUELLA = '7c0b896791726146'

def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def evaluar(model, X, y):
    # Sin término de regularización, misma inferencia para ambos conjuntos.
    loss, acc = model.evaluate(X, y, batch_size=BATCH, verbose=0)
    return {'loss': float(loss), 'accuracy': float(acc), 'n': len(y)}

if not (ROOT / 'preparar_datos.py').exists():
    raise FileNotFoundError('No se encontro preparar_datos.py junto al script.')
if not (ROOT / 'dataset' / 'train' / 'NORM' / 'train_normal_ (103).jpg').exists():
    raise FileNotFoundError(
        'La imagen ya no esta en dataset/train/NORM. Restaurala TEMPORALMENTE '
        'a su ubicacion original antes de ejecutar este script: la particion '
        'debe reconstruirse igual que en las pruebas anteriores.')

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
datos = runpy.run_path(str(ROOT / 'preparar_datos.py'))
x_train = np.asarray(datos['x_train']); y_train = np.asarray(datos['y_train']).reshape(-1)
x_val = np.asarray(datos['x_val']); y_val = np.asarray(datos['y_val']).reshape(-1)
if len(x_train) != 1280 or len(x_val) != 320:
    raise RuntimeError(f'Particion cambiada: train={len(x_train)} val={len(x_val)}; se esperaba 1280/320.')
if int(y_val[INDICE]) != 1:
    raise RuntimeError('La muestra 278 ya no tiene etiqueta NORM: abortado para evitar comparar particiones distintas.')
hash_actual = hashlib.sha256(np.ascontiguousarray(x_val[INDICE]).tobytes()).hexdigest()[:16]
if hash_actual != HUELLA:
    raise RuntimeError(f'La muestra VAL_278 no coincide: huella {hash_actual}, esperaba {HUELLA}. '
                       'Verifica que preparar_datos.py y dataset no hayan cambiado.')
mascara = np.ones(len(y_val), dtype=bool); mascara[INDICE] = False
x_val_filtrado, y_val_filtrado = x_val[mascara], y_val[mascara]
assert len(y_val_filtrado) == 319
print('Particion original reconstruida: 1280 train / 320 validacion.')
print('Comparacion secundaria: 319 validacion, excluida VAL_278. Training intacto.')

# Analisis de sensibilidad REAL sin entrenar nada: checkpoints originales.
base = {}
for s in (42, 123, 2026):
    ruta = ROOT / 'modelos' / f'vgg19_prueba04_gap_seed{s}.keras'
    if ruta.exists():
        mod = load_model(ruta)
        base[str(s)] = {'validacion_original': evaluar(mod, x_val, y_val),
                        'validacion_sin_278': evaluar(mod, x_val_filtrado, y_val_filtrado)}
        del mod
        tf.keras.backend.clear_session()
    else:
        print('Aviso: checkpoint no encontrado para semilla', s, ruta)
write('comparacion_checkpoints.json', base)

# NUEVO ENTRENAMIENTO EXPLORATORIO con conjunto TRAIN sin cambios.
# Evitar 'ganancias' aparentes de rendimiento por retirar deliberadamente un caso dificil.
tf.keras.backend.clear_session()
random.seed(SEMILLA)
np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)
model = crear_modelo()
class Comparables(Callback):
    def __init__(self):
        super().__init__(); self.filas = []
    def on_epoch_end(self, epoch, logs=None):
        tr = evaluar(self.model, x_train, y_train)
        va_fil = evaluar(self.model, x_val_filtrado, y_val_filtrado)
        va_full = evaluar(self.model, x_val, y_val)
        self.filas.append({'epoca':epoch+1, 'train_loss':tr['loss'],
                           'val_sin_278_loss':va_fil['loss'],
                           'val_original_loss':va_full['loss'],
                           'train_accuracy':tr['accuracy'],
                           'val_sin_278_accuracy':va_fil['accuracy'],
                           'val_original_accuracy':va_full['accuracy']})
        write('perdidas_comparables_por_epoca.json', self.filas)

comparables = Comparables()
callbacks = [comparables,
             EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
             ModelCheckpoint(filepath=str(CHECKPOINT), monitor='val_loss', save_best_only=True, verbose=1)]
inicio = time.time()
historial = model.fit(x_train, y_train, epochs=20, batch_size=BATCH, shuffle=True,
                     validation_data=(x_val_filtrado,y_val_filtrado),
                     callbacks=callbacks, verbose=1).history
tiempo = time.time() - inicio
write('historial.json', historial)
mejor = load_model(CHECKPOINT)
resumen = {
    'tipo': 'sensibilidad exploratoria: muestra excluida de validacion despues del split',
    'semilla':SEMILLA, 'modelo': 'VGG19 GAP LR 0.00005',
    'muestra_excluida':'VAL_278_7c0b896791726146',
    'n_train':len(y_train), 'n_val_original':len(y_val),
    'n_val_secundaria':len(y_val_filtrado),
    'mejor_epoca_val_filtrada':int(np.argmin(historial['val_loss'])+1),
    'mejor_val_loss_filtrada':float(min(historial['val_loss'])),
    'pesos_guardados':str(CHECKPOINT),
    'mejor_checkpoint_entrenamiento':evaluar(mejor,x_train,y_train),
    'mejor_checkpoint_validacion_original':evaluar(mejor,x_val,y_val),
    'mejor_checkpoint_validacion_sin_muestra':evaluar(mejor,x_val_filtrado,y_val_filtrado),
    'tiempo_segundos_incluye_evaluaciones_por_epoca':tiempo,
    'advertencia': 'La muestra se eligio por error previo. Validacion filtrada no es una estimacion independiente de generalizacion. Comparar tambien en la validacion ORIGINAL; CC sigue reservado.'
}
write('resumen_prueba.json', resumen)

def grafica(x,y1,y2,label1,label2,titulo,ruta):
    plt.figure(figsize=(10,5.5))
    plt.plot(x,y1,'o-',label=label1)
    plt.plot(x,y2,'s-',label=label2)
    plt.xlabel('Epoca'); plt.ylabel('Entropia cruzada'); plt.title(titulo)
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(OUT / ruta,dpi=160); plt.close()

e = list(range(1,len(historial['loss'])+1))
grafica(e,historial['loss'],historial['val_loss'], 'Entrenamiento (fit)',
        'Validacion filtrada (fit)','VGG19 - sensibilidad sin VAL_278: fit','grafica_perdida_fit.png')
r = comparables.filas
grafica(e,[z['train_loss'] for z in r],[z['val_sin_278_loss'] for z in r],
        'Entrenamiento (inferencia)','Validacion sin 278 (inferencia)',
        'VGG19 - sensibilidad: perdida comparable','grafica_perdida_comparable.png')
grafica(e,[z['val_original_loss'] for z in r],[z['val_sin_278_loss'] for z in r],
        'Validacion original (320)','Validacion filtrada (319)',
        'VGG19 - mismo modelo por epoca, dos conjuntos de validacion','comparacion_validacion_original_vs_filtrada.png')
print('\nPRUEBA COMPLETADA. Carpeta:',OUT)
print('Mejor val sin 278:',resumen['mejor_val_loss_filtrada'])
print('En misma epoca, val ORIGINAL:',resumen['mejor_checkpoint_validacion_original'])
