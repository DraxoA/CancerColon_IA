"""Analiza los errores de validacion de los 3 checkpoints VGG19 GAP.

Requisitos en la misma carpeta: preparar_datos.py y carpeta modelos/ con
vgg19_prueba04_gap_seed{42,123,2026}.keras. No entrena ni usa dataset/CC.

Salida: resultados/vgg19_prueba05_analisis_errores/
 - resumen_analisis.json
 - predicciones_validacion.csv (320 x 3 predicciones, puntuaciones y CE)
 - errores_validacion.csv
 - comparacion_errores_por_imagen.csv
 - imagenes_error/ (vistas previas de muestras mal clasificadas)

IMPORTANTE: los indices de validacion son confiables SOLO si preparar_datos.py
sigue igual que cuando se entrenaron los 3 modelos. Los nombres originales se
informan solo cuando el programa logra verificar una coincidencia numerica.
"""
from pathlib import Path
import csv
import hashlib
import json
import random
import runpy

import cv2
import numpy as np
import tensorflow as tf
from keras.models import load_model
from keras.applications.vgg19 import preprocess_input as vgg_preprocess

BASE_DIR = Path(__file__).resolve().parent
SALIDA = BASE_DIR / 'resultados' / 'vgg19_prueba05_analisis_errores'
IMAGENES = SALIDA / 'imagenes_error'
SALIDA.mkdir(parents=True, exist_ok=True)
IMAGENES.mkdir(parents=True, exist_ok=True)
SEMILLAS = (42, 123, 2026)
CLASES = {0: 'POLY', 1: 'NORM'}
BATCH_SIZE = 8


def guardar_json(ruta, dato):
    with open(ruta, 'w', encoding='utf-8') as f:
        json.dump(dato, f, ensure_ascii=False, indent=2)


def guardar_csv(ruta, registros, campos):
    with open(ruta, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=campos, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(registros)


def vista_rgb(imagen):
    """Inversion aproximada para vista previa; no usar para diagnostico."""
    a = np.asarray(imagen, dtype=np.float32)
    mn, mx = float(a.min()), float(a.max())
    if mn < -5 and mx < 260:  # probablemente preprocess_input de VGG19 (caffe)
        bgr = a + np.array([103.939, 116.779, 123.68], dtype=np.float32)
        rgb = bgr[..., ::-1]
    elif -0.05 <= mn and mx <= 1.05:
        rgb = a * 255
    elif -1.1 <= mn and mx <= 1.1:
        rgb = (a + 1) * 127.5
    else:
        rgb = a
    return np.clip(rgb, 0, 255).astype(np.uint8)


def encontrar_ruta_verificada(imagen, carpeta_dataset):
    """Busca coincidencias EXACTAS tras transformaciones estandar (cv2).

    Una coincidencia puede faltar por otro metodo de lectura/resize; no infiere
    la fuente si los valores numericos no coinciden.
    """
    if not carpeta_dataset.is_dir():
        return None
    a = np.asarray(imagen, dtype=np.float32)
    alto, ancho = a.shape[:2]
    hallazgos = []
    for ruta in sorted(carpeta_dataset.rglob('*')):
        if ruta.suffix.lower() not in ('.jpg', '.jpeg', '.png') or not ruta.is_file():
            continue
        # Solo dataset/train, nunca CC.
        try:
            bgr = cv2.imread(str(ruta))
            if bgr is None:
                continue
            bgr = cv2.resize(bgr, (ancho, alto), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            rgb = bgr[..., ::-1].copy()
            candidatos = (
                rgb, bgr, rgb / 255.0, bgr / 255.0,
                vgg_preprocess(rgb.copy()),
                (rgb / 127.5) - 1.0,
            )
            if any(np.allclose(a, c, rtol=0, atol=1e-4) for c in candidatos):
                hallazgos.append(str(ruta.relative_to(BASE_DIR)))
                if len(hallazgos) > 1:
                    break
        except (ValueError, cv2.error):
            continue
    return hallazgos[0] if len(hallazgos) == 1 else None


print('Reconstruyendo validacion desde preparar_datos.py ...')
script = BASE_DIR / 'preparar_datos.py'
if not script.is_file():
    raise FileNotFoundError(f'No existe {script}. Coloca este archivo junto a preparar_datos.py original.')
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
datos = runpy.run_path(str(script))
x_val = np.asarray(datos['x_val'])
y_val = np.asarray(datos['y_val']).reshape(-1).astype(int)
if len(x_val) != len(y_val) or len(x_val) != 320:
    raise ValueError(f'Se esperaban 320 imagenes de validacion: x={len(x_val)}, y={len(y_val)}. Verifica preparar_datos.py.')
if set(np.unique(y_val)) - {0, 1}:
    raise ValueError('Etiquetas inesperadas. Se esperaba POLY=0 y NORM=1.')
print('Validacion:', len(y_val), 'imagenes; POLY=', int(sum(y_val == 0)), 'NORM=', int(sum(y_val == 1)))

# Crear identificadores de contenido para reconocer muestras entre ejecuciones.
filas = []
for i, (x, y) in enumerate(zip(x_val, y_val)):
    huella = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
    filas.append({'indice_validacion': i, 'id_muestra': f'VAL_{i:03d}_{huella}',
                  'etiqueta_real': CLASES[y], 'etiqueta_real_id': int(y)})

predicciones = {}
for semilla in SEMILLAS:
    ruta = BASE_DIR / 'modelos' / f'vgg19_prueba04_gap_seed{semilla}.keras'
    if not ruta.is_file():
        raise FileNotFoundError(f'Falta el checkpoint: {ruta}. No se modifico ningun modelo.')
    print(f'Analizando semilla {semilla} ...')
    modelo = load_model(str(ruta), compile=False)
    probabilidades = np.asarray(modelo.predict(x_val, batch_size=BATCH_SIZE, verbose=0))
    if probabilidades.shape != (len(y_val), 2):
        raise ValueError(f'Salida incorrecta del modelo semilla {semilla}: {probabilidades.shape}')
    if not np.allclose(probabilidades.sum(axis=1), 1., atol=1e-3):
        raise ValueError(f'Las salidas del modelo {semilla} no parecen probabilidades Softmax.')
    pred = probabilidades.argmax(axis=1)
    ce = -np.log(np.clip(probabilidades[np.arange(len(y_val)), y_val], 1e-12, 1.))
    predicciones[semilla] = pred
    for i, fila in enumerate(filas):
        pref = f'semilla_{semilla}_'
        fila[pref + 'prediccion'] = CLASES[int(pred[i])]
        fila[pref + 'prob_POLY'] = round(float(probabilidades[i, 0]), 10)
        fila[pref + 'prob_NORM'] = round(float(probabilidades[i, 1]), 10)
        fila[pref + 'prob_clase_real'] = round(float(probabilidades[i, y_val[i]]), 10)
        fila[pref + 'entropia_cruzada'] = round(float(ce[i]), 8)
        fila[pref + 'error'] = int(pred[i] != y_val[i])
    print(f'  Errores: {int((pred != y_val).sum())} | CE media: {ce.mean():.8f} | CE suma: {ce.sum():.6f}')
    del modelo
    tf.keras.backend.clear_session()

indices_error = [i for i, f in enumerate(filas) if any(f[f'semilla_{s}_error'] for s in SEMILLAS)]
print('Muestras unicas con errores:', len(indices_error))
for i in indices_error:
    f = filas[i]
    f['errores_entre_tres_semillas'] = sum(f[f'semilla_{s}_error'] for s in SEMILLAS)
    destino = IMAGENES / (f['id_muestra'] + '.png')
    rgb = vista_rgb(x_val[i])
    cv2.imwrite(str(destino), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    f['vista_previa'] = str(destino.relative_to(BASE_DIR))

# El mapeo a rutas se intenta solamente para las muestras con error.
print('Buscando rutas originales mediante coincidencia numerica (opcional) ...')
carpeta_train = BASE_DIR / 'dataset' / 'train'
for i in indices_error:
    f = filas[i]
    ruta = encontrar_ruta_verificada(x_val[i], carpeta_train)
    f['ruta_original_verificada'] = ruta or 'NO_VERIFICADA'
    if ruta:
        print('  Coincidencia exacta:', f['id_muestra'], ruta)

campos_pred = ['indice_validacion', 'id_muestra', 'etiqueta_real']
for s in SEMILLAS:
    campos_pred.extend([f'semilla_{s}_{v}' for v in (
        'prediccion', 'prob_POLY', 'prob_NORM', 'prob_clase_real', 'entropia_cruzada', 'error')])
campos_error = campos_pred + ['errores_entre_tres_semillas', 'ruta_original_verificada', 'vista_previa']
guardar_csv(SALIDA / 'predicciones_validacion.csv', filas, campos_pred)
errores = [filas[i] for i in indices_error]
guardar_csv(SALIDA / 'errores_validacion.csv', errores, campos_error)
guardar_csv(SALIDA / 'comparacion_errores_por_imagen.csv',
            sorted(errores, key=lambda f: (-f['errores_entre_tres_semillas'], f['indice_validacion'])), campos_error)

resumen = {
    'objetivo': 'Identificar errores y comparar probabilidades de los tres checkpoints de VGG19 GAP',
    'cantidad_validacion': len(y_val),
    'distribucion_validacion': {'POLY': int((y_val == 0).sum()), 'NORM': int((y_val == 1).sum())},
    'semillas': {},
    'cantidad_muestras_distintas_con_error': len(indices_error),
    'indices_con_error_en_las_tres_semillas': [i for i in indices_error if filas[i]['errores_entre_tres_semillas'] == 3],
    'muestras_con_error': [{k: f.get(k) for k in (
        'indice_validacion', 'id_muestra', 'etiqueta_real', 'errores_entre_tres_semillas',
        'ruta_original_verificada', 'vista_previa')} for f in errores],
    'advertencias': [
        'La identificacion por indice depende de que preparar_datos.py y el conjunto train sean identicos a los usados durante la prueba 04.',
        'No se analiza CC; no se usan datos de evaluacion final.',
        'Una ruta original solo se muestra si se verifica por coincidencia numerica. NO_VERIFICADA no implica que el archivo no exista.',
        'Las vistas previas se reconstruyen de los tensores; comprobar colores con la imagen original antes de interpretarlas.',
        'Una diferencia de entropia cruzada puede deberse a la confianza de una o pocas muestras; revisar predicciones_validacion.csv.',
    ],
}
for s in SEMILLAS:
    sf = f'semilla_{s}_'
    valores_ce = np.array([f[sf + 'entropia_cruzada'] for f in filas], dtype=float)
    resumen['semillas'][str(s)] = {
        'errores': int(sum(f[sf + 'error'] for f in filas)),
        'exactitud': float(1 - np.mean([f[sf + 'error'] for f in filas])),
        'entropia_cruzada_media': float(valores_ce.mean()),
        'suma_entropia_cruzada': float(valores_ce.sum()),
        'id_muestras_erroneas': [f['id_muestra'] for f in filas if f[sf + 'error']],
        'peor_contribucion_ce': [
            {'id_muestra': f['id_muestra'], 'etiqueta_real': f['etiqueta_real'],
             'prediccion': f[sf + 'prediccion'],
             'prob_clase_real': f[sf + 'prob_clase_real'],
             'entropia_cruzada': f[sf + 'entropia_cruzada']}
            for f in sorted(filas, key=lambda z: -z[sf + 'entropia_cruzada'])[:5]
        ],
    }
guardar_json(SALIDA / 'resumen_analisis.json', resumen)
print('\nANALISIS TERMINADO. Archivos en:', SALIDA)
print('Enviar resumen_analisis.json, errores_validacion.csv y, si es posible, las vistas previas de imagenes_error/.')
