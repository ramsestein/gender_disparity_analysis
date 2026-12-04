"""
c00_merge_consecutive_speakers.py
=================================
Fusiona las filas consecutivas del mismo speaker en cada CSV de
final_reports/csv_cleaned/, generando final_reports/csv_merged/.

Reglas de agregación:
  - start_time = min, end_time = max
  - duration   = suma
  - text       = concatenación con espacio
  - word_count, num_imperatives = suma
  - marcadores de actitud = proporción de segmentos del turno (media)
  - interruption_success = presencia de al menos uno (max)
  - sentiment / emotion = moda
  - echoing_score = media
  - gender / speaker / gender_confidence = primer valor
  - lexical_diversity = media ponderada por word_count
                        (no se puede recomponer el tokenizador del paso NLP externo)
  - wpm = word_count_total / (duration_total / 60)   [recalculado]

Columnas estructurales recalculadas tras la fusión (porque tras fusionar,
las filas consecutivas siempre son de speakers distintos):
  - intervention_id, turn_number = 1..N
  - latency_s[i]            = start[i] - end[i-1]
  - has_overlap[i]          = end[i] > start[i+1]
  - overlap_duration[i]     = max(0, end[i] - start[i+1])
  - interrupts_previous[i]  = start[i] < end[i-1]
  - interrupted_by_next[i]  = has_overlap[i]

Salida: final_reports/csv_merged/<mismo_nombre>.csv
"""

import os

import numpy as np
import pandas as pd
from pathlib import Path

BASE    = Path(__file__).resolve().parent.parent
SRC_DIR = BASE / "final_reports" / "csv_cleaned"
OUT_DIR = BASE / "final_reports" / "csv_merged"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Marcadores de actitud/estilo: se agregan como PROPORCIÓN de segmentos del
# turno con el marcador (comparable a las tasas por segmento del análisis original).
PROPORTION_COLS = [
    "is_question", "has_hedge", "has_disagreement", "has_agreement",
    "has_apology", "has_courtesy", "has_title", "has_vulnerability",
    "is_backchannel", "is_mansplaining", "has_attribution",
]
# Eventos que siguen siendo binarios (presencia de al menos uno en el turno).
EVENT_COLS = ["interruption_success"]

ORIGINAL_COLS = [
    "intervention_id", "start_time", "end_time", "duration", "speaker",
    "gender", "gender_confidence", "text", "has_overlap", "overlap_duration",
    "interrupts_previous", "interrupted_by_next", "turn_number", "is_question",
    "num_imperatives", "has_hedge", "has_apology", "has_courtesy",
    "has_agreement", "has_disagreement", "has_title", "has_vulnerability",
    "is_backchannel", "latency_s", "interruption_success", "echoing_score",
    "is_mansplaining", "has_attribution", "sentiment", "emotion", "wpm",
    "lexical_diversity", "word_count",
]


def _mode(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return None
    return s.value_counts().index[0]


def merge_session(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("start_time").reset_index(drop=True)
    df["_run"] = (df["speaker"] != df["speaker"].shift()).cumsum()

    # Asegurar tipos numéricos antes de agregar
    for c in PROPORTION_COLS + EVENT_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    for c in ["duration", "word_count", "num_imperatives", "echoing_score",
              "wpm", "lexical_diversity", "gender_confidence"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    agg = {
        "start_time":        ("start_time", "min"),
        "end_time":          ("end_time", "max"),
        "duration":          ("duration", "sum"),
        "speaker":           ("speaker", "first"),
        "gender":            ("gender", "first"),
        "gender_confidence": ("gender_confidence", "first"),
        "text":              ("text", lambda x: " ".join(x.dropna().astype(str))),
        "word_count":        ("word_count", "sum"),
        "num_imperatives":   ("num_imperatives", "sum"),
        "echoing_score":     ("echoing_score", "mean"),
        "sentiment":         ("sentiment", _mode),
        "emotion":           ("emotion", _mode),
    }
    for c in PROPORTION_COLS:
        if c in df.columns:
            agg[c] = (c, "mean")
    for c in EVENT_COLS:
        if c in df.columns:
            agg[c] = (c, "max")

    merged = df.groupby("_run").agg(**agg).reset_index(drop=True)

    # lexical_diversity ponderada por word_count (no recomponemos el tokenizador original)
    df["_ldw"] = df["lexical_diversity"].fillna(0) * df["word_count"].fillna(0)
    ld_num = df.groupby("_run")["_ldw"].sum()
    ld_den = df.groupby("_run")["word_count"].sum().replace(0, np.nan)
    merged["lexical_diversity"] = (ld_num / ld_den).fillna(0).to_numpy()

    # wpm recalculado a partir de los totales
    merged["wpm"] = np.where(
        merged["duration"] > 0,
        merged["word_count"] / (merged["duration"] / 60.0),
        0.0,
    )

    # Recalcular columnas estructurales sobre los runs fusionados
    merged = merged.sort_values("start_time").reset_index(drop=True)
    n = len(merged)
    start = merged["start_time"].to_numpy()
    end = merged["end_time"].to_numpy()

    merged["intervention_id"] = range(1, n + 1)
    merged["turn_number"] = range(1, n + 1)

    latency = np.zeros(n)
    has_overlap = np.zeros(n, dtype=int)
    overlap_dur = np.zeros(n)
    interrupts_prev = np.zeros(n, dtype=int)
    interrupted_next = np.zeros(n, dtype=int)

    for i in range(n):
        if i > 0:
            latency[i] = round(float(start[i] - end[i - 1]), 2)
            if start[i] < end[i - 1]:
                interrupts_prev[i] = 1
        if i < n - 1 and end[i] > start[i + 1]:
            has_overlap[i] = 1
            overlap_dur[i] = round(float(end[i] - start[i + 1]), 2)
            interrupted_next[i] = 1

    merged["latency_s"] = latency
    merged["has_overlap"] = has_overlap
    merged["overlap_duration"] = overlap_dur
    merged["interrupts_previous"] = interrupts_prev
    merged["interrupted_by_next"] = interrupted_next

    # Reordenar columnas como el original (y conservar extras si las hubiera)
    cols = [c for c in ORIGINAL_COLS if c in merged.columns]
    extra = [c for c in merged.columns if c not in ORIGINAL_COLS]
    return merged[cols + extra]


def passthrough_session(df: pd.DataFrame) -> pd.DataFrame:
    """Unidad = intervención: conserva las filas de csv_cleaned sin fusionar,
    con los indicadores como 0/1 igual que en la salida fusionada."""
    df = df.copy()
    flags = PROPORTION_COLS + EVENT_COLS + [
        "has_overlap", "interrupts_previous", "interrupted_by_next"]
    for c in flags:
        if c in df.columns:
            df[c] = df[c].astype(bool).astype(int)
    cols = [c for c in ORIGINAL_COLS if c in df.columns]
    extra = [c for c in df.columns if c not in ORIGINAL_COLS]
    return df[cols + extra]


def main():
    # GD_UNIT=intervention (lo fija _run_pipeline_from_xlsx.py --unit intervention):
    # todo el pipeline trabaja con las intervenciones de csv_cleaned sin fusionar.
    unit = os.environ.get("GD_UNIT", "turn")
    if unit not in ("turn", "intervention"):
        raise SystemExit(f"GD_UNIT debe ser 'turn' o 'intervention', no {unit!r}")
    process = merge_session if unit == "turn" else passthrough_session

    csv_files = sorted(SRC_DIR.glob("*.csv"))
    if unit == "turn":
        print(f"Fusionando filas consecutivas de {len(csv_files)} sesiones...")
        print(f"  Actitud -> proporcion; eventos -> presencia. Salida: {OUT_DIR.name}\n")
    else:
        print(f"Unidad = intervención: se copian {len(csv_files)} sesiones sin fusionar "
              f"a {OUT_DIR.name}\n")

    total_in = total_out = 0
    for f in csv_files:
        df = pd.read_csv(f)
        merged = process(df)
        merged.to_csv(OUT_DIR / f.name, index=False)
        total_in += len(df)
        total_out += len(merged)
        if len(df) != len(merged):
            print(f"  {f.name}: {len(df)} -> {len(merged)} filas")

    print(f"\n  TOTAL: {total_in} -> {total_out} filas "
          f"(-{total_in - total_out}, {(total_in - total_out) / total_in * 100:.1f}%)")
    print(f"  Salida: {OUT_DIR}")


if __name__ == "__main__":
    main()
