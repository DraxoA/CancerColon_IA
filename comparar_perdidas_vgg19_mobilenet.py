"""Comparacion de perdidas de las pruebas exploratorias con 319 muestras de validacion.

Uso (desde la carpeta principal del proyecto):
    python comparar_perdidas_vgg19_mobilenet.py

Opcionalmente especificar las rutas a los JSON:
    python comparar_perdidas_vgg19_mobilenet.py --vgg "ruta/al/json" --mobilenet "ruta/al/json"

No reentrena modelos ni modifica datos. Usa las perdidas COMPARABLES
calculadas en modo inferencia (sin Dropout activo). No confundir estas
metricas filtradas con una validacion independiente.
"""
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DEFAULT_VGG = BASE / "resultados" / "vgg19_prueba06_sensibilidad_sin_val278" / "perdidas_comparables_por_epoca.json"
DEFAULT_MOBILE = BASE / "resultados" / "mobilenetv2_prueba05_sensibilidad_sin_muestra" / "perdidas_comparables_por_epoca.json"
OUTPUT = BASE / "resultados" / "comparacion_perdidas_filtradas"


def cargar(ruta, campos, nombre):
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontro el JSON de {nombre}: {ruta}\n"
                                f"Usa --vgg o --mobilenet para indicar su ubicacion real.")
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    if not isinstance(datos, list) or not datos:
        raise ValueError(f"El JSON de {nombre} debe ser una lista no vacia de epocas: {ruta}")
    sal = []
    for i, fila in enumerate(datos, 1):
        try:
            epoca = int(fila["epoca"])
            train = float(fila[campos[0]])
            val = float(fila[campos[1]])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Formato inesperado de {nombre} en registro {i}: {exc}") from exc
        if epoca != i:
            raise ValueError(f"Epoca inesperada para {nombre}: {epoca}; esperada {i}")
        sal.append((epoca, train, val))
    return sal


def estilo():
    plt.grid(alpha=0.25)
    plt.xlabel("Epocas")
    plt.ylabel("Entropia cruzada (perdida)")
    plt.xticks(range(1, 21))
    plt.legend()
    plt.tight_layout()


def guardar_figura(nombre):
    plt.savefig(OUTPUT / nombre, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Generado: {OUTPUT / nombre}")


def main():
    parser = argparse.ArgumentParser(description="Compara las perdidas de VGG19 y MobileNetV2")
    parser.add_argument("--vgg", type=Path, default=DEFAULT_VGG, help="JSON comparable de VGG19 prueba 06")
    parser.add_argument("--mobilenet", type=Path, default=DEFAULT_MOBILE, help="JSON comparable de MobileNetV2 prueba 05")
    args = parser.parse_args()

    vgg = cargar(args.vgg, ("train_loss", "val_sin_278_loss"), "VGG19")
    mobile = cargar(args.mobilenet, ("train_loss_inferencia", "val_filtrada_loss_inferencia"), "MobileNetV2")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Grafica 1: ambas curvas train/val de los dos modelos.
    plt.figure(figsize=(12, 6))
    plt.plot([r[0] for r in vgg], [r[1] for r in vgg], "o-", label="VGG19 - Entrenamiento")
    plt.plot([r[0] for r in vgg], [r[2] for r in vgg], "s--", label="VGG19 - Validacion (319)")
    plt.plot([r[0] for r in mobile], [r[1] for r in mobile], "^-", label="MobileNetV2 - Entrenamiento")
    plt.plot([r[0] for r in mobile], [r[2] for r in mobile], "d--", label="MobileNetV2 - Validacion (319)")
    plt.title("Comparacion de perdidas - VGG19 vs MobileNetV2")
    estilo()
    guardar_figura("01_comparacion_entrenamiento_validacion.png")

    # Grafica 2: exclusivamente las validaciones, para ver diferencias con claridad.
    plt.figure(figsize=(12, 6))
    plt.plot([r[0] for r in vgg], [r[2] for r in vgg], "s-", label="VGG19 - Validacion filtrada (319)")
    plt.plot([r[0] for r in mobile], [r[2] for r in mobile], "o-", label="MobileNetV2 - Validacion filtrada (319)")
    plt.title("Comparacion de las perdidas de validacion")
    estilo()
    guardar_figura("02_comparacion_solo_validacion.png")

    # Grafica 3: detalle opcional, especialmente util por la escala distinta.
    plt.figure(figsize=(12, 6))
    plt.plot([r[0] for r in vgg], [r[2] for r in vgg], "s-", label="VGG19 - Validacion")
    plt.plot([r[0] for r in mobile], [r[2] for r in mobile], "o-", label="MobileNetV2 - Validacion")
    plt.yscale("log")
    plt.title("Perdida de validacion - escala logaritmica")
    estilo()
    guardar_figura("03_comparacion_validacion_escala_log.png")

    mejor_vgg = min(vgg, key=lambda r: r[2])
    mejor_mobile = min(mobile, key=lambda r: r[2])
    resultados = {
        "nota": "Validacion filtrada de 319 imagenes; muestra excluida tras identificar un error. Analisis de sensibilidad, no validacion externa.",
        "VGG19": {"mejor_epoca": mejor_vgg[0], "perdida_entrenamiento_en_mejor_epoca": mejor_vgg[1], "mejor_perdida_validacion": mejor_vgg[2]},
        "MobileNetV2": {"mejor_epoca": mejor_mobile[0], "perdida_entrenamiento_en_mejor_epoca": mejor_mobile[1], "mejor_perdida_validacion": mejor_mobile[2]},
    }
    (OUTPUT / "resumen_comparacion.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUTPUT / "curvas_comparadas.csv").open("w", newline="", encoding="utf-8-sig") as archivo:
        writer = csv.writer(archivo)
        writer.writerow(["epoca", "vgg_train", "vgg_val_319", "mobile_train", "mobile_val_319"])
        for i in range(max(len(vgg), len(mobile))):
            a = vgg[i] if i < len(vgg) else None
            b = mobile[i] if i < len(mobile) else None
            writer.writerow([i+1, a[1] if a else "", a[2] if a else "", b[1] if b else "", b[2] if b else ""])
    print("\nMejores epocas (pérdida de validación filtrada):")
    for nombre in ("VGG19", "MobileNetV2"):
        res = resultados[nombre]
        print(f"  {nombre}: epoca {res['mejor_epoca']}, val_loss={res['mejor_perdida_validacion']:.8f}")
    print("Nota: no comparar las curvas filtradas como prueba independiente de generalizacion.")


if __name__ == "__main__":
    main()
