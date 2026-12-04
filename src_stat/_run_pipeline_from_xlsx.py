"""
_run_pipeline_from_xlsx.py
==========================
Re-ejecuta todos los análisis que dependen de esicm_talks_grouped_9_groups_new.xlsx.

Orden:
  Fase 0 – Fusión de filas consecutivas del mismo speaker (csv_cleaned → csv_merged)
    1. c00_merge_consecutive_speakers.py

  Fase 1 – Enriquecimiento de CSVs (csv_enriched/)
    1. enrich_speakers.py
    2. _patch_missed_matches.py
    3. _public_intros.py           (genera public_intros.csv)
    4. _fix_gender_errors.py        (corrige género en csv_merged + csv_enriched)
    5. scholar_enrich_public.py     (rellena citas/país de "public" vía Scholar)

  Fase 2 – Dataset de usuarios (c01–c23)
    c01 → c23  en orden numérico

  Fase 3 – Análisis de publicación (p01–p23)
    p01 → p23  en orden numérico

Uso:
  python src_stat/_run_pipeline_from_xlsx.py                       # turnos agrupados
  python src_stat/_run_pipeline_from_xlsx.py --unit intervention   # intervenciones
    (c00 no fusiona; resultados copiados a final_reports/resultados_intervenciones)
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS = BASE.parent / "final_reports" / "resultados"

parser = argparse.ArgumentParser(description="Re-ejecuta el pipeline estadístico.")
parser.add_argument(
    "--unit", choices=("turn", "intervention"), default="turn",
    help="turn (por defecto): turnos agrupados (csv_merged) y resultados en "
         "final_reports/resultados. intervention: intervenciones de csv_cleaned "
         "sin fusionar; al terminar, los resultados se copian a "
         "final_reports/resultados_intervenciones (después conviene volver a "
         "ejecutar con --unit turn para regenerar final_reports/resultados).")
args = parser.parse_args()
env = {**os.environ, "GD_UNIT": args.unit}

SCRIPTS = [
    # ── Fase 0: fusión de filas consecutivas del mismo speaker ─────────────
    "c00_merge_consecutive_speakers.py",
    # ── Fase 1: enriquecimiento ──────────────────────────────────────────────
    "enrich_speakers.py",
    "_patch_missed_matches.py",
    "_public_intros.py",
    "_fix_gender_errors.py",
    "scholar_enrich_public.py",
    # ── Fase 2: cadena c0x ──────────────────────────────────────────────────
    "c01_build_user_dataset.py",
    "c02_cluster_analysis.py",
    "c03_enrich_user_dataset.py",
    "c04_cluster_enriched.py",
    "c05_gender_name_validation.py",
    "c06_gender_corrected_bias.py",
    "c07_new_vars_bias_predictors.py",
    "c08_mixed_effects.py",
    "c09_groups_bias.py",
    "c10_interruption_temporal.py",
    "c11_propensity_matching.py",
    "c12_regression_predictors.py",
    "c13_nonlinear_explainable.py",
    "c14_shap.py",
    "c15_interactions.py",
    "c16_session_bias.py",
    "c17_markov_turns.py",
    "c18_geography.py",
    "c19_bayesian.py",
    "c20_power_analysis.py",
    "c21_female_moderator.py",
    "c22_enrich_excel_and_graphs.py",
    "c23_add_next_member_flag.py",
    # ── Fase 3: análisis de publicación ─────────────────────────────────────
    "p01_effect_sizes.py",
    "p02_fdr_correction.py",
    "p03_mixed_models.py",
    "p04_question_response.py",
    "p05_appropriation.py",
    "p06_power_positions.py",
    "p07_predictive_model.py",
    "p08_icc_reporting.py",
    "p09_assumptions.py",
    "p10_partial_corrs.py",
    "p11_confidence_intervals.py",
    "p12_master_table.py",
    "p13_climate_analysis.py",
    "p14_backlash_analysis.py",
    "p15_explaining_pattern.py",
    "p16_sticky_floor.py",
    "p17_segregation.py",
    "p18_temporal_evolution.py",
    "p19_qualitative_cases.py",
    "p20_subgroups.py",
    "p21_power_analysis.py",
    "p22_sensitivity.py",
    "p23_plots.py",
]

failed = []

for script in SCRIPTS:
    path = BASE / script
    if not path.exists():
        print(f"[SKIP]  {script}  (no encontrado)")
        continue

    print(f"\n{'='*60}")
    print(f"  >> {script}")
    print(f"{'='*60}")

    result = subprocess.run(
        [sys.executable, str(path)],
        capture_output=False,   # imprime en tiempo real
        text=True,
        env=env,
    )

    if result.returncode != 0:
        print(f"[FALLO] {script}  (código {result.returncode})")
        failed.append(script)
    else:
        print(f"[OK]    {script}")

print("\n" + "="*60)
if failed:
    print(f"COMPLETADO CON {len(failed)} FALLO(S):")
    for s in failed:
        print(f"  - {s}")
else:
    print("PIPELINE COMPLETADO SIN ERRORES")
print("="*60)

if args.unit == "intervention":
    # Copia de los resultados por intervención (docs/ no se toca)
    dest = RESULTS.parent / "resultados_intervenciones"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for sub in ("csv", "graficos"):
        if (RESULTS / sub).exists():
            shutil.copytree(RESULTS / sub, dest / sub)
    for f in RESULTS.iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)
    print(f"Resultados por intervención copiados a {dest}")
    print("Ejecuta ahora con --unit turn para regenerar final_reports/resultados.")
