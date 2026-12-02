#!/usr/bin/env python3
"""
Script auxiliar: exporta la lista de hablantes revisados a mano con aux_review_gender.py

aux_review_gender.py presenta, uno a uno, los hablantes en los que el método de
pitch (F0) y el modelo wav2vec2 no coinciden; el investigador escucha ~5 s de
audio y fija el género. La decisión se guarda en
fuentes/gender_classification/<sesión>.json con "manual_correction": true.

Este script recoge esos casos y los escribe en un CSV con:
  session, speaker              sesión y etiqueta de diarización
  pitch_gender, median_f0_hz    resultado del método de pitch (umbral 165 Hz)
  model_gender, model_confidence resultado de wav2vec2
  automatic_gender              asignación automática antes de la revisión
                                (en desacuerdo, 05_gender_classification.py
                                usa la del modelo)
  final_gender                  género fijado tras escuchar el audio
  changed                       True si la revisión cambió la asignación
  n_interventions               nº de intervenciones del hablante en
                                final_reports/csv_cleaned (si existe)

Uso:
    python src/aux_export_gender_review.py
    python src/aux_export_gender_review.py --output final_reports/resultados/docs/manual_gender_review.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gender-dir", default="fuentes/gender_classification")
    parser.add_argument("--cleaned-dir", default="final_reports/csv_cleaned")
    parser.add_argument("--output", default="final_reports/resultados/docs/manual_gender_review.csv")
    args = parser.parse_args()

    gender_dir, cleaned_dir = Path(args.gender_dir), Path(args.cleaned_dir)
    rows = []
    n_speakers = 0
    for json_path in sorted(gender_dir.glob("*.json")):
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        results = data.get("results", data)

        counts = {}
        cleaned_path = cleaned_dir / f"{json_path.stem}_report.csv"
        if cleaned_path.exists():
            counts = pd.read_csv(cleaned_path, usecols=["speaker"])["speaker"].value_counts().to_dict()

        for speaker, info in results.items():
            if not isinstance(info, dict):
                continue
            n_speakers += 1
            if not info.get("manual_correction"):
                continue
            model_gender = info.get("model_method", {}).get("gender")
            rows.append({
                "session": json_path.stem,
                "speaker": speaker,
                "pitch_gender": info.get("pitch_method", {}).get("gender"),
                "median_f0_hz": info.get("pitch_method", {}).get("median_f0"),
                "model_gender": model_gender,
                "model_confidence": info.get("model_method", {}).get("confidence"),
                "automatic_gender": model_gender,
                "final_gender": info["final_gender"],
                "changed": info["final_gender"] != model_gender,
                "n_interventions": counts.get(speaker, 0),
            })

    out = pd.DataFrame(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)

    n_changed = int(out["changed"].sum()) if len(out) else 0
    print(f"Hablantes clasificados: {n_speakers}")
    print(f"Revisados a mano (desacuerdo pitch vs. modelo): {len(out)}")
    print(f"  confirmaron la asignación del modelo: {len(out) - n_changed}")
    print(f"  cambiaron la asignación (se quedó la del pitch): {n_changed}")
    print(f"Guardado en: {output}")


if __name__ == "__main__":
    main()
