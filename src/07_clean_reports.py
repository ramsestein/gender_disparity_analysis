#!/usr/bin/env python3
"""
Script 7: Limpieza de reportes  (final_reports/csv  ->  final_reports/csv_cleaned)

Toma la salida de 06_final_report.py (un CSV por sesión, una fila por segmento
de diarización/transcripción) y genera la unidad de análisis "intervención".
Por cada sesión aplica, en este orden:

  1. Normalización de texto: se elimina todo carácter que no sea alfanumérico
     (\\w, Unicode), espacio en blanco o uno de  . , ! ? ' " -
     Así desaparecen artefactos de codificación/ASR como el carácter de
     reemplazo U+FFFD, %, &, *, =, |, <, >, $, …, –, ℃ o emojis.
     No se colapsan espacios ni se cambia el uso de mayúsculas.
  2. Se descartan los segmentos que quedan sin texto.
  3. Se descartan los micro-segmentos de menos de 0,3 s (duration < 0.3).
  4. Se fusionan los segmentos consecutivos del mismo hablante separados por
     menos de 0,5 s (start_i - end_{i-1} < 0.5, donde end_{i-1} es el final de
     la intervención ya fusionada). En cada fusión:
       - start_time            = el del primer segmento
       - end_time              = máximo de los end_time
       - duration              = end_time - start_time (solo se recalcula si
                                 hubo fusión; si no, se conserva la de 06)
       - text                  = textos unidos con un espacio
       - has_overlap           = True si algún segmento tenía overlap
       - overlap_duration      = suma de los overlap_duration
       - interrupts_previous   = el del primer segmento
       - interrupted_by_next   = el del último segmento
       - speaker, gender, gender_confidence = los del primer segmento
     Los indicadores de overlap/interrupción NO se recalculan: se heredan de
     06_final_report.py, que los calculó sobre todos los segmentos originales.
  5. Se renumera intervention_id (1..N) y se recalcula turn_number (aumenta en
     cada cambio de hablante).

Validación: con la salida de 06_final_report.py regenerada a partir de
fuentes/transcription y fuentes/gender_classification (20.506 segmentos), este
script reproduce byte a byte las 13 columnas estructurales de los 75 CSV de
final_reports/csv_cleaned usados en el estudio (12.138 intervenciones).

Las columnas lingüísticas (is_question, has_hedge, ..., sentiment, emotion) se
añaden después con src/08_linguistic_features.py.

Uso:
    python src/07_clean_reports.py
    python src/07_clean_reports.py --input-dir final_reports/csv --output-dir final_reports/csv_cleaned
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

# Columnas que produce 06_final_report.py (y que conserva csv_cleaned)
REPORT_COLS = [
    "intervention_id", "start_time", "end_time", "duration", "speaker",
    "gender", "gender_confidence", "text", "has_overlap", "overlap_duration",
    "interrupts_previous", "interrupted_by_next", "turn_number",
]

MERGE_GAP_S = 0.5      # fusionar si el hueco con la intervención previa es < 0,5 s
MIN_DURATION_S = 0.3   # descartar segmentos de duración < 0,3 s

# Todo lo que no sea alfanumérico, espacio o . , ! ? ' " -  se elimina
_INVALID_CHARS = re.compile(r"[^\w\s.,!?'\"-]")


def normalize_text(text):
    """Elimina artefactos de codificación/ASR y recorta espacios en los extremos."""
    if not isinstance(text, str):
        return ""
    return _INVALID_CHARS.sub("", text).strip()


def clean_session(df):
    """Aplica normalización, filtrado y fusión a un reporte de 06_final_report.py."""
    missing = [c for c in REPORT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"faltan columnas de 06_final_report.py: {missing}")

    df = df[REPORT_COLS].copy()
    df["text"] = df["text"].map(normalize_text)

    # 2-3. Sin texto o micro-segmentos
    df = df[(df["text"] != "") & (df["duration"] >= MIN_DURATION_S)]

    # 4. Fusión de segmentos consecutivos del mismo hablante
    merged = []
    for seg in df.to_dict("records"):
        prev = merged[-1] if merged else None
        if (prev is not None
                and seg["speaker"] == prev["speaker"]
                and seg["start_time"] - prev["end_time"] < MERGE_GAP_S):
            prev["end_time"] = max(prev["end_time"], seg["end_time"])
            prev["duration"] = prev["end_time"] - prev["start_time"]
            prev["text"] = f"{prev['text']} {seg['text']}"
            prev["has_overlap"] = bool(prev["has_overlap"] or seg["has_overlap"])
            prev["overlap_duration"] += seg["overlap_duration"]
            prev["interrupted_by_next"] = seg["interrupted_by_next"]
        else:
            merged.append(dict(seg))

    out = pd.DataFrame(merged, columns=REPORT_COLS)

    # 5. Renumeración y turnos
    out["intervention_id"] = range(1, len(out) + 1)
    out["turn_number"] = (out["speaker"] != out["speaker"].shift()).cumsum()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input-dir", default="final_reports/csv",
                        help="CSV de 06_final_report.py (por defecto: final_reports/csv)")
    parser.add_argument("--output-dir", default="final_reports/csv_cleaned",
                        help="destino (por defecto: final_reports/csv_cleaned)")
    args = parser.parse_args()

    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    files = sorted(input_dir.glob("*_report.csv"))
    if not files:
        sys.exit(f"No se encontraron *_report.csv en {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SCRIPT 7: LIMPIEZA DE REPORTES")
    print("=" * 70)
    print(f"Entrada: {input_dir.resolve()}")
    print(f"Salida:  {output_dir.resolve()}")
    print(f"Reglas:  texto normalizado, se descartan vacíos y < {MIN_DURATION_S} s, "
          f"se fusiona el mismo hablante con hueco < {MERGE_GAP_S} s")
    print("-" * 70)

    n_in = n_out = 0
    for path in files:
        raw = pd.read_csv(path)
        cleaned = clean_session(raw)
        cleaned.to_csv(output_dir / path.name, index=False)
        n_in += len(raw)
        n_out += len(cleaned)
        print(f"  {path.name[:60]:60s} {len(raw):5d} -> {len(cleaned):5d}")

    print("-" * 70)
    print(f"Sesiones: {len(files)} | segmentos: {n_in} -> intervenciones: {n_out}")
    print("Siguiente paso: python src/08_linguistic_features.py")


if __name__ == "__main__":
    main()
