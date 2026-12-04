"""Corrige los errores de género detectados por validación nombre vs. voz.

Los casos se leen de config/gender_fixes.csv (columnas: session_stem,
speaker, wrong_gender, correct_gender), de modo que no haya que tocar el
código al re-versionar los datos.

Aplica la corrección en csv_merged/ (fuente canónica para c01 y p0x) y en
csv_enriched/ para mantener ambas carpetas consistentes.
"""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA_DIRS = [
    BASE / "final_reports" / "csv_merged",
    BASE / "final_reports" / "csv_enriched",
]

CONFIG_PATH = Path(__file__).resolve().parent / "config" / "gender_fixes.csv"

fixes_df = pd.read_csv(CONFIG_PATH).fillna("")
FIXES = list(fixes_df[["session_stem", "speaker", "wrong_gender", "correct_gender"]]
             .itertuples(index=False, name=None))

total_fixed = 0
for data_dir in DATA_DIRS:
    print(f"\n  Directorio: {data_dir.name}")
    for stem, speaker, wrong, correct in FIXES:
        path = data_dir / f"{stem}.csv"
        if not path.exists():
            print(f"  NO ENCONTRADO: {path.name}")
            continue
        df = pd.read_csv(path)
        mask = df["speaker"] == speaker
        df.loc[mask, "gender"] = correct
        df.to_csv(path, index=False)
        total_fixed += int(mask.sum())
        print(f"  OK  {stem[:55]:55s} | {speaker} | {wrong} -> {correct}  (filas={int(mask.sum())})")

print(f"\n  Total filas corregidas: {total_fixed}")
