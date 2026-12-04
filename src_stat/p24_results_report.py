#!/usr/bin/env python3
"""
p24_results_report.py
=====================
Genera el informe de resultados en Markdown a partir de las salidas del
pipeline (p01-p23 y c01-c23), para una unidad de análisis:

  python src_stat/p24_results_report.py --unit intervention
      lee final_reports/resultados_intervenciones  ->  docs/STATISTICAL_RESULTS.md
  python src_stat/p24_results_report.py --unit turn
      lee final_reports/resultados                 ->  docs/STATISTICAL_RESULTS_TURNS.md

Las tablas descriptivas que no guarda ningún script (tamaño de muestra, medias
y medianas, sentimiento, equidad por sesión, correlaciones) se recalculan aquí
con el mismo cargador que usan p01-p23 (core/utils.load_data):
  - intervention: csv_cleaned sin fusionar + correcciones de género de
    config/gender_fixes.csv (lo mismo que produce c00 con --unit intervention)
  - turn:         csv_merged (salida de c00 + _fix_gender_errors.py)

Con --compare-dir se añade una sección que compara las pruebas de género
con otra ejecución (p. ej. la de referencia con búsqueda por subcadena).
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import utils  # noqa: E402

BASE = HERE.parent
FR = BASE / "final_reports"
DOCS = FR / "resultados" / "docs"

UNITS = {
    "intervention": {
        "results": FR / "resultados_intervenciones",
        "out": DOCS / "STATISTICAL_RESULTS.md",
        "label": "intervention",
        "label_pl": "interventions",
    },
    "turn": {
        "results": FR / "resultados",
        "out": DOCS / "STATISTICAL_RESULTS_TURNS.md",
        "label": "turn",
        "label_pl": "turns",
    },
}

FLAG_VARS = [
    "is_question", "has_hedge", "has_disagreement", "has_agreement",
    "has_courtesy", "has_apology", "has_title", "has_attribution",
    "has_vulnerability", "has_overlap", "interrupts_previous",
    "interrupted_by_next", "interruption_success", "is_backchannel",
    "is_mansplaining",
]
NUM_VARS = ["duration", "word_count", "lexical_diversity", "wpm", "latency_s",
            "overlap_duration", "echoing_score", "num_imperatives",
            "conflict_score", "assertiveness_score"]


# ---------------------------------------------------------------------------
# utilidades de formato
# ---------------------------------------------------------------------------
def fnum(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "Yes" if x else "No"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if x != 0 and (abs(x) < 10 ** -d or abs(x) >= 1e6):
        return f"{x:.2e}"
    return f"{x:.{d}f}"


def fp(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return str(p)
    if np.isnan(p):
        return "–"
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"


def fpct(x, d=2):
    try:
        return f"{float(x) * 100:.{d}f}%"
    except (TypeError, ValueError):
        return "–"


def table(df, fmt=None, index=False):
    """DataFrame -> tabla Markdown. fmt: {col: función}."""
    fmt = fmt or {}
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in fmt:
                cells.append(fmt[c](v))
            elif isinstance(v, str):
                cells.append(v.replace("Cramr", "Cramér"))
            elif str(c).lower() == "cluster" and pd.notna(v):
                cells.append(str(int(v)))
            else:
                cells.append(fnum(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def read(path):
    return pd.read_csv(path) if path.exists() else None


def read_txt(path):
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


# ---------------------------------------------------------------------------
# datos de análisis (mismo cargador que p01-p23)
# ---------------------------------------------------------------------------
def build_intervention_dir(tmp):
    """csv_cleaned sin fusionar + correcciones de género (como c00 --unit intervention)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("c00", HERE / "c00_merge_consecutive_speakers.py")
    c00 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c00)
    fixes = pd.read_csv(HERE / "config" / "gender_fixes.csv").fillna("")
    for f in sorted((FR / "csv_cleaned").glob("*_report.csv")):
        df = c00.passthrough_session(pd.read_csv(f))
        for _, fx in fixes[fixes["session_stem"] == f.stem].iterrows():
            df.loc[df["speaker"] == fx["speaker"], "gender"] = fx["correct_gender"]
        df.to_csv(Path(tmp) / f.name, index=False)


def load_unit_data(unit):
    if unit == "turn":
        utils.INPUT_DIR = FR / "csv_merged"
        return utils.load_data()
    tmp = tempfile.mkdtemp(prefix="gd_interv_")
    build_intervention_dir(tmp)
    utils.INPUT_DIR = Path(tmp)
    return utils.load_data()


# ---------------------------------------------------------------------------
# secciones
# ---------------------------------------------------------------------------
def sec_sample(df, L):
    n = len(df)
    m = (df.gender == "male").sum()
    f = (df.gender == "female").sum()
    users = df.groupby(["session", "speaker"]).gender.first()
    return table(pd.DataFrame({
        "Metric": ["Sessions", f"Total {L['label_pl']}", f"Male {L['label_pl']}",
                   f"Female {L['label_pl']}", "Unique speakers (session × speaker)",
                   "Male / female speakers", "Total speaking time (h)"],
        "Value": [f"{df.session.nunique()}", f"{n:,}", f"{m:,} ({m / n:.1%})",
                  f"{f:,} ({f / n:.1%})", f"{len(users):,}",
                  f"{(users == 'male').sum()} / {(users == 'female').sum()}",
                  f"{df.duration.sum() / 3600:.1f}"],
    }))


def sec_descriptives(df):
    rows = []
    for v in NUM_VARS:
        if v not in df.columns:
            continue
        mm, ff = df.loc[df.gender == "male", v], df.loc[df.gender == "female", v]
        rows.append([v, mm.mean(), mm.std(), mm.median(), ff.mean(), ff.std(), ff.median()])
    num = pd.DataFrame(rows, columns=["Variable", "Mean M", "SD M", "Median M",
                                      "Mean F", "SD F", "Median F"])
    rows = []
    for v in FLAG_VARS:
        if v in df.columns:
            x = pd.to_numeric(df[v], errors="coerce").fillna(0)
            rows.append([v, x[df.gender == "male"].mean(), x[df.gender == "female"].mean()])
    cat = pd.DataFrame(rows, columns=["Variable", "Rate M", "Rate F"])
    return ("### Numeric variables\n\n" + table(num) +
            "\n\n### Binary variables (rate of interventions with the marker; "
            "for turns, mean proportion of segments)\n\n" +
            table(cat, {"Rate M": fpct, "Rate F": fpct}))


def sec_master(R):
    d = read(R / "MASTER_STATISTICAL_RESULTS.csv")
    if d is None:
        return "_Not available._"
    out = pd.DataFrame({
        "Variable": d.variable,
        "Test": d.test_type.str.replace("Cramr", "Cramér", regex=False),
        "M": [fnum(a) if pd.notna(a) else fpct(b) for a, b in zip(d.mean_male, d.rate_male)],
        "F": [fnum(a) if pd.notna(a) else fpct(b) for a, b in zip(d.mean_female, d.rate_female)],
        "Effect size": d.effect_size.map(fnum),
        "Magnitude": d.magnitude,
        "p": d.p_original.map(fp),
        "p FDR": d.p_fdr_corrected.map(fp),
        "Sig. after FDR": d.significant_after_fdr.map(lambda x: "Yes" if x else "No"),
        "p mixed model": d.p_mixed_model.map(fp),
        "Direction": d.direction,
    })
    return table(out)


def sec_assumptions(R):
    d = read(R / "p09_assumptions_check.csv")
    if d is None:
        return "_Not available._"
    return table(d[["variable", "shapiro_p_male", "shapiro_p_female", "levene_p",
                    "test_actually_used", "final_p_value"]],
                 {c: fp for c in ["shapiro_p_male", "shapiro_p_female", "levene_p", "final_p_value"]})


def sec_ci(R):
    n = read(R / "p11_confidence_intervals_numeric.csv")
    c = read(R / "p11_confidence_intervals_categorical.csv")
    parts = []
    if n is not None:
        parts.append("### Numeric variables (difference M − F)\n\n" + table(n))
    if c is not None:
        cc = pd.DataFrame({
            "variable": c.variable,
            "Rate M [95% CI]": [f"{fpct(a)} [{fpct(b)}; {fpct(cu)}]" for a, b, cu in
                                zip(c.rate_male, c.rate_male_ci_lower, c.rate_male_ci_upper)],
            "Rate F [95% CI]": [f"{fpct(a)} [{fpct(b)}; {fpct(cu)}]" for a, b, cu in
                                zip(c.rate_female, c.rate_female_ci_lower, c.rate_female_ci_upper)],
            "Difference M − F [95% CI]": [f"{fpct(a)} [{fpct(b)}; {fpct(cu)}]" for a, b, cu in
                                          zip(c.difference, c.ci_diff_lower, c.ci_diff_high)],
        })
        parts.append("### Binary variables (Wilson score intervals)\n\n" + table(cc))
    return "\n\n".join(parts) or "_Not available._"


def sec_mixed(R):
    icc = read(R / "p08_icc_summary.csv")
    mm = read(R / "p03_mixed_models_summary.csv")
    parts = []
    if icc is not None:
        parts.append("### Intraclass correlation (session)\n\n" + table(icc))
    if mm is not None:
        parts.append("### Gender effect with session random intercept\n\n" +
                     table(mm, {"p_naive": fp, "p_mixed_model": fp}))
    return "\n\n".join(parts) or "_Not available._"


def sec_qa(R):
    st = read(R / "p04_question_response_stats.csv")
    mx = read(R / "p04_response_matrix_counts.csv")
    pairs = read(R / "p04_qa_raw_pairs.csv")
    parts = []
    if pairs is not None:
        parts.append(f"Question–response pairs: **{len(pairs):,}**.")
    if st is not None:
        parts.append("### Response duration by questioner gender (s)\n\n" +
                     table(st, {"p_mixed": fp}))
    if mx is not None:
        cnt = mx.set_index("questioner_gender")
        pct = cnt.div(cnt.sum(axis=1), axis=0)
        parts.append("### Who responds to whom (counts)\n\n" + table(cnt, index=True) +
                     "\n\n### Who responds to whom (% of each questioner's questions)\n\n" +
                     table(pct, {c: fpct for c in pct.columns}, index=True))
    if pairs is not None and "ignored" in pairs.columns:
        ig = pairs.groupby("questioner_gender").ignored.mean().rename("ignored rate").to_frame()
        parts.append("### Ignored questions (response echoing < 0.1)\n\n" +
                     table(ig, {"ignored rate": fpct}, index=True))
    return "\n\n".join(parts) or "_Not available._"


def matrix_pct(R, name, caption):
    d = read(R / name)
    if d is None:
        return ""
    d = d.set_index(d.columns[0])
    return f"### {caption}\n\n" + table(d, {c: lambda v: f"{float(v):.2f}%" for c in d.columns}, index=True)


def sec_appropriation(R, df):
    parts = [matrix_pct(R, "p05_appropriation_matrix.csv",
                        "Appropriation (echoing > 0.3 without attribution), % of transitions"),
             matrix_pct(R, "p05_amplification_matrix.csv",
                        "Amplification (echoing > 0.3 with attribution), % of transitions")]
    txt = read_txt(R / "p05_appropriation_asymmetry_score.txt")
    if txt:
        parts.append(f"{txt} (percentage points).")
    # echoing y atribución por transición
    rows = []
    for s, g in df.sort_values(["session", "start_time"]).groupby("session", sort=False):
        prev = g.gender.shift()
        rows.append(pd.DataFrame({"prev": prev, "cur": g.gender, "echo": g.echoing_score,
                                  "attr": pd.to_numeric(g.has_attribution, errors="coerce")}))
    t = pd.concat(rows).dropna(subset=["prev"])
    t["Transition"] = t.prev.str[0].str.upper() + "→" + t.cur.str[0].str.upper()
    agg = t.groupby("Transition").agg(n=("echo", "size"), mean_echoing=("echo", "mean"),
                                      attribution_rate=("attr", "mean")).reset_index()
    parts.append("### Echoing and attribution by transition\n\n" +
                 table(agg, {"attribution_rate": fpct}))
    return "\n\n".join(p for p in parts if p)


def sec_simple(R, name, fmt=None):
    d = read(R / name)
    return table(d, fmt) if d is not None else "_Not available._"


def sec_txt(R, name):
    t = read_txt(R / name)
    return ("```\n" + t + "\n```") if t else "_Not available._"


def sec_explaining(R, df):
    x = pd.to_numeric(df.is_mansplaining, errors="coerce").fillna(0)
    rates = pd.DataFrame({"Gender": ["male", "female"],
                          "is_mansplaining rate": [x[df.gender == "male"].mean(),
                                                   x[df.gender == "female"].mean()]})
    out = ("`is_mansplaining` (woman → man transitions only, see METHOD 6.5):\n\n" +
           table(rates, {"is_mansplaining rate": fpct}))
    n_f = int((x[df.gender == "female"] > 0).sum())
    if n_f:
        who = "case comes from a speaker" if n_f == 1 else "cases come from speakers"
        out += (f"\n\nThe {n_f} female {who} whose gender was corrected "
                "(`config/gender_fixes.csv`) after `is_mansplaining` had been computed with "
                "the original voice-based gender.")
    p15 = read(R / "p15_explaining_pattern_test.csv")
    if p15 is not None:
        out += ("\n\n`p15_explaining_pattern.py` (interruption with disagreement markers), "
                "gender test:\n\n" + table(p15, {"p_value": fp}))
    return out


def sec_affect(df):
    parts = []
    for v in ["sentiment", "emotion"]:
        if v in df.columns:
            ct = pd.crosstab(df[v], df.gender, normalize="columns")
            parts.append(f"### {v.capitalize()} (% of each gender)\n\n" +
                         table(ct, {c: fpct for c in ct.columns}, index=True))
    return "\n\n".join(parts)


def sec_equity(df, L):
    t = df.groupby(["session", "gender"]).duration.sum().unstack(fill_value=0)
    for c in ["male", "female"]:
        if c not in t.columns:
            t[c] = 0.0
    tot = t.male + t.female
    e = pd.DataFrame({"Session": t.index.str.replace("_report.csv", "", regex=False),
                      "% M": t.male / tot * 100, "% F": t.female / tot * 100})
    e["Parity index"] = np.minimum(e["% M"], e["% F"]) / np.maximum(e["% M"], e["% F"])
    e[f"N {L['label_pl']}"] = df.groupby("session").size().reindex(t.index).values
    e = e.sort_values("Parity index", ascending=False).reset_index(drop=True)
    pct_f = {"% M": lambda v: f"{v:.1f}", "% F": lambda v: f"{v:.1f}"}
    n = len(e)
    summary = (f"Sessions with male dominance (> 70% of speaking time): "
               f"{(e['% M'] > 70).sum()}; female dominance: {(e['% F'] > 70).sum()}; "
               f"parity index ≥ 0.85: {(e['Parity index'] >= 0.85).sum()} of {n} "
               f"({(e['Parity index'] >= 0.85).mean():.1%}).")
    return (summary + "\n\n### Most equitable sessions\n\n" + table(e.head(5), pct_f) +
            "\n\n### Least equitable sessions\n\n" + table(e.tail(5), pct_f) +
            "\n\n### All sessions\n\n" + table(e, pct_f))


def sec_corr(df):
    cols = [c for c in ["duration", "word_count", "lexical_diversity", "wpm", "latency_s",
                        "overlap_duration", "echoing_score", "num_imperatives"] if c in df.columns]
    parts = []
    for lab, sub in [("All", df), ("Male", df[df.gender == "male"]),
                     ("Female", df[df.gender == "female"])]:
        c = sub[cols].corr().round(2)
        parts.append(f"### {lab}\n\n" + table(c, {k: lambda v: f"{v:.2f}" for k in c.columns},
                                              index=True))
    return "\n\n".join(parts)


# --- nivel usuario ------------------------------------------------------------
def sec_clusters(C):
    parts = []
    for name, cap in [("cluster_method_comparison.csv", "Basic clustering (c02): method comparison"),
                      ("cluster_gender_distribution.csv", "Basic clustering (c02): gender (%) by cluster"),
                      ("c04_gender_by_cluster.csv", "Enriched clustering (c04): gender by cluster"),
                      ("c04_role_by_cluster.csv", "Enriched clustering (c04): role by cluster")]:
        d = read(C / name)
        if d is not None:
            parts.append(f"### {cap}\n\n" + table(d))
    return "\n\n".join(parts) or "_Not available._"


def sig_rows(d, pcol="p_value", alpha=0.05):
    return d[pd.to_numeric(d[pcol], errors="coerce") < alpha]


def sec_bias_cluster(C):
    parts = []
    d = read(C / "c04_gender_bias_by_cluster.csv")
    if d is not None:
        s = sig_rows(d)[["cluster", "variable", "mean_female", "mean_male", "cohens_d",
                         "p_value", "n_female", "n_male"]]
        parts.append("### Significant gender differences by enriched cluster (c04, p < 0.05)\n\n" +
                     table(s, {"p_value": fp}))
    d = read(C / "c06_gender_bias_corrected.csv")
    if d is not None:
        s = sig_rows(d, "p_obs")[["cluster", "variable", "cohens_d_obs", "cohens_d_corr",
                                  "p_obs", "p_adj_mc", "robust"]]
        parts.append("### Correction for gender misclassification (c06, Rogan-Gladen + "
                     "Monte Carlo), variables with observed p < 0.05\n\n" +
                     table(s, {"p_obs": fp, "p_adj_mc": fp}))
    return "\n\n".join(parts) or "_Not available._"


def sec_models(C):
    parts = []
    for out, cart, gbm, shap in [("Mansplaining", "c13_cart_mansplain.csv", "c13_gbm_mansplain.csv",
                                  "c14_shap_mansplain.csv"),
                                 ("Being interrupted (women)", "c13_cart_interrupted.csv",
                                  "c13_gbm_interrupted.csv", "c14_shap_interrupted.csv")]:
        frames = []
        for name, col in [(cart, "importance_gini"), (gbm, "importance_gbm"), (shap, "mean_abs_shap")]:
            d = read(C / name)
            if d is not None:
                frames.append(d.sort_values(col, ascending=False).head(6).reset_index(drop=True)
                              .rename(columns={"feature": f"feature ({col})"}))
        if frames:
            parts.append(f"### {out}: top predictors (CART, GBM, SHAP)\n\n" +
                         table(pd.concat(frames, axis=1)))
    d = read(C / "c13_milp_selected.csv")
    if d is not None:
        parts.append("### MILP best subset (K = 6)\n\n" + table(d))
    return "\n\n".join(parts) or "_Not available._"


def sec_regression(C):
    parts = []
    for name, cap in [("c12_ols_mansplaining.csv", "Mansplaining"),
                      ("c12_ols_interrupted_women.csv", "Being interrupted (women)")]:
        d = read(C / name)
        if d is not None:
            s = sig_rows(d, "p_OLS")[["label", "beta_OLS", "p_OLS", "beta_Ridge", "beta_Lasso"]]
            r2 = d[["R2_OLS", "R2_Ridge", "R2_Lasso"]].iloc[0]
            parts.append(f"### {cap} (significant OLS terms; R² OLS {fnum(r2.R2_OLS)}, "
                         f"Ridge {fnum(r2.R2_Ridge)}, Lasso {fnum(r2.R2_Lasso)})\n\n" +
                         table(s, {"p_OLS": fp}))
    return "\n\n".join(parts) or "_Not available._"


def sec_strata(C):
    parts = []
    for name, cap, pcol in [("c15_interactions.csv", "Interactions (c15)", "p"),
                            ("c07_specialty_gender_gap.csv", "By specialty (c07)", "p"),
                            ("c07_role_gender_gap.csv", "By role (c07)", "p"),
                            ("c09_group_bias_gap.csv", "By topic group (c09)", "p_value"),
                            ("c18_geography_bias.csv", "By region (c18)", "p")]:
        d = read(C / name)
        if d is not None:
            s = sig_rows(d, pcol)
            parts.append(f"### {cap}: rows with p < 0.05 ({len(s)} of {len(d)})\n\n" +
                         (table(s, {pcol: fp}) if len(s) else "_None._"))
    return "\n\n".join(parts) or "_Not available._"


def sec_session(C):
    parts = []
    d = read(C / "c21_female_moderator.csv")
    if d is not None:
        parts.append("### Moderation composition (c21)\n\n" +
                     table(d, {c: fp for c in d.columns if c.startswith("p_")}))
    d = read(C / "c17_markov_transitions.csv")
    if d is not None:
        tot = d[["MM", "MF", "FM", "FF"]].sum()
        mm, mf, fm, ff = tot.MM, tot.MF, tot.FM, tot.FF
        parts.append("### Turn transitions pooled over sessions (c17)\n\n" + table(pd.DataFrame({
            "Transition": ["M→M", "M→F", "F→M", "F→F"],
            "n": [int(mm), int(mf), int(fm), int(ff)],
            "P(next | current)": [mm / (mm + mf), mf / (mm + mf), fm / (fm + ff), ff / (fm + ff)],
        }), {"P(next | current)": fpct}))
    d = read(C / "c16_session_bias.csv")
    if d is not None:
        cols = [c for c in ["pct_female", "n_speakers", "has_female_mod", "mean_log_cit"] if c in d.columns]
        from scipy.stats import spearmanr
        rows = []
        for c in cols:
            ok = d[[c, "bias_score"]].dropna()
            r, p = spearmanr(ok[c], ok.bias_score)
            rows.append([c, r, p, len(ok)])
        parts.append("### Session bias score vs structural predictors (c16, Spearman)\n\n" +
                     table(pd.DataFrame(rows, columns=["predictor", "rho", "p", "n sessions"]),
                           {"p": fp}))
    return "\n\n".join(parts) or "_Not available._"


def compare_section(R, R0):
    a = read(R / "MASTER_STATISTICAL_RESULTS.csv")
    b = read(R0 / "MASTER_STATISTICAL_RESULTS.csv")
    if a is None or b is None:
        return "_Not available._"
    m = b[["variable", "p_original", "p_fdr_corrected", "significant_after_fdr"]].merge(
        a[["variable", "p_original", "p_fdr_corrected", "significant_after_fdr"]],
        on="variable", suffixes=(" (substring)", " (word)"))
    m["Change"] = np.where(m["significant_after_fdr (substring)"] == m["significant_after_fdr (word)"],
                           "same", "CHANGES")
    out = ["### Intervention-level gender tests (p01–p02)\n\n" +
           table(m, {c: fp for c in m.columns if c.startswith("p_")} |
                 {c: (lambda x: "Yes" if x else "No") for c in m.columns if c.startswith("significant")})]
    # nivel usuario: filas cuya significación (p < 0.05) cambia
    rows = []
    for name, pcol, key in [
            ("c04_gender_bias_by_cluster.csv", "p_value", ["cluster", "variable"]),
            ("c06_gender_bias_corrected.csv", "p_adj_mc", ["cluster", "variable"]),
            ("c07_role_gender_gap.csv", "p", ["role", "variable"]),
            ("c07_specialty_gender_gap.csv", "p", ["specialty", "variable"]),
            ("c09_group_bias_gap.csv", "p_value", ["group", "variable"]),
            ("c11_psm_results.csv", "p_matched", ["variable"]),
            ("c15_interactions.csv", "p", ["moderator", "group", "outcome"]),
            ("c18_geography_bias.csv", "p", ["region", "outcome"])]:
        x, y = read(R0 / "csv" / name), read(R / "csv" / name)
        if x is None or y is None:
            continue
        mm = x.merge(y, on=key, suffixes=("_s", "_w"))
        ps = pd.to_numeric(mm[pcol + "_s"], errors="coerce")
        pw = pd.to_numeric(mm[pcol + "_w"], errors="coerce")
        n_s, n_w = int((ps < 0.05).sum()), int((pw < 0.05).sum())
        changed = mm[(ps < 0.05) != (pw < 0.05)]
        detail = "; ".join(
            f"{' / '.join(str(r[k]) for k in key)}: p {fp(r[pcol + '_s'])} → {fp(r[pcol + '_w'])}"
            for _, r in changed.iterrows()) or "none"
        rows.append([name.replace(".csv", ""), pcol, n_s, n_w, detail])
    out.append("### User-level analyses: number of rows with p < 0.05 and rows that cross "
               "the threshold\n\n" + table(pd.DataFrame(
                   rows, columns=["Output", "p column", "Significant (substring)",
                                  "Significant (word)", "Rows that change"])))
    x, y = read(R0 / "csv" / "c19_bayesian_results.csv"), read(R / "csv" / "c19_bayesian_results.csv")
    if x is not None and y is not None:
        b = x[["label", "post_mean", "p_M_gt_F"]].merge(
            y[["label", "post_mean", "p_M_gt_F"]], on="label", suffixes=(" (substring)", " (word)"))
        out.append("### Bayesian estimation (c19)\n\n" + table(b))
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--unit", choices=UNITS, required=True)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compare-dir", type=Path, default=None,
                    help="otra ejecución con la que comparar la significación (opcional)")
    args = ap.parse_args()

    L = UNITS[args.unit]
    R = args.results_dir or L["results"]
    C = R / "csv"
    out = args.out or L["out"]
    df = load_unit_data(args.unit)

    s = []
    add = s.append
    add(f"# STATISTICAL RESULTS — unit of analysis: {L['label']}\n")
    add(f"_Generated by `src_stat/p24_results_report.py --unit {args.unit}` from "
        f"`{R.relative_to(BASE).as_posix()}`. Dictionary markers use whole-word matching "
        f"(`src/08_linguistic_features.py`, default `--match word`). "
        f"Gender comparisons are male vs female; M = male, F = female._\n")
    if args.unit == "turn":
        add("_Unit = turn: consecutive interventions of the same speaker merged by "
            "`c00_merge_consecutive_speakers.py`; binary markers become the proportion of "
            "the turn's segments that carry them._\n")
    sections = [
        ("Sample", sec_sample(df, L)),
        ("Descriptive statistics by gender", sec_descriptives(df)),
        ("Complete inferential summary (p01–p03, p11)", sec_master(R)),
        ("Assumption checks (p09)", sec_assumptions(R)),
        ("Effect sizes (p01)", sec_simple(R, "p01_effect_sizes_table.csv")),
        ("Multiple comparison correction (p02, Benjamini-Hochberg)",
         sec_txt(R, "p02_fdr_global_summary.txt") + "\n\n" +
         sec_simple(R, "p02_fdr_correction_summary.csv", {"p_original": fp, "p_fdr_corrected": fp})),
        ("Confidence intervals (p11)", sec_ci(R)),
        ("Mixed-effects models (p03, p08)", sec_mixed(R)),
        ("Question–response asymmetry (p04)", sec_qa(R)),
        ("Idea appropriation and amplification (p05)", sec_appropriation(R, df)),
        ("Power positions: first and last speaker (p06)",
         sec_simple(R, "p06_boundary_speakers_distribution.csv", {"p_value": fp}) + "\n\n" +
         sec_simple(R, "p06_boundary_characteristics.csv", {"p_value": fp})),
        ("Predictive model of interruption success (p07)",
         sec_simple(R, "p07_model_comparison_results.csv") + "\n\n" +
         sec_simple(R, "p07_odds_ratios_table.csv")),
        ("Partial correlations (p10)", sec_simple(R, "p10_partial_correlations.csv", {
            "p_diff": fp, "pair": lambda v: str(v).replace("_scorex", "_score × ")})),
        ("Interruption climate (p13)",
         sec_simple(R, "p13_climate_anova.csv", {"PR(>F)": fp, "Unnamed: 0": str}) + "\n\n" +
         sec_simple(R, "p13_climate_interaction_means.csv")),
        ("Assertiveness backlash (p14)", sec_txt(R, "p14_backlash_interpretation.txt")),
        ("Explaining pattern (p15)", sec_explaining(R, df)),
        ("Sticky floor: time to first intervention (p16)",
         sec_simple(R, "p16_sticky_floor_stats.csv") + "\n\n" +
         sec_txt(R, "p16_sticky_floor_test_results.txt") + "\n\n" +
         sec_simple(R, "p16_first_intervention_characteristics.csv", {"p_value": fp})),
        ("Turn transitions (p17)",
         sec_simple(R, "p17_transition_matrix_test.csv") + "\n\n" +
         sec_simple(R, "p17_cross_gender_transitions_characteristics.csv")),
        ("Temporal evolution by session quartile (p18)",
         sec_simple(R, "p18_temporal_trends_regression.csv", {"p_value": fp}) + "\n\n" +
         sec_simple(R, "p18_temporal_interaction_tests.csv", {"interaction_p_value": fp})),
        ("Subgroups by conflict level (p20)", sec_simple(R, "p20_subgroup_analysis_conflict.csv")),
        ("Power analysis (p21)", sec_simple(R, "p21_power_analysis.csv")),
        ("Sensitivity to the appropriation threshold (p22)", sec_simple(R, "p22_sensitivity_analysis.csv")),
        ("Sentiment and emotion", sec_affect(df)),
        ("Speaking-time equity by session", sec_equity(df, L)),
        ("Correlation matrices", sec_corr(df)),
        ("User level: clustering (c02, c04)", sec_clusters(C)),
        ("User level: gender differences by cluster (c04, c06)", sec_bias_cluster(C)),
        ("User level: name-based gender validation (c05)", _c05(C)),
        ("User level: propensity score matching (c11)", sec_simple(C, "c11_psm_results.csv", {"p_matched": fp})),
        ("User level: mixed-effects models (c08)", sec_simple(C, "c08_mixed_effects_results.csv",
                                                             {"p_M1": fp, "p_M2": fp})),
        ("User level: linear models (c12)", sec_regression(C)),
        ("User level: CART, GBM, MILP and SHAP (c13, c14)", sec_models(C)),
        ("User level: stratified analyses (c07, c09, c15, c18)", sec_strata(C)),
        ("User level: Bayesian estimation (c19)", sec_simple(C, "c19_bayesian_results.csv")),
        ("User level: power analysis (c20)", sec_simple(C, "c20_power_analysis.csv")),
        ("Session level (c16, c17, c21)", sec_session(C)),
    ]
    if args.compare_dir:
        sections.append(("Effect of the matching rule on the gender tests "
                         "(substring vs whole-word dictionaries)",
                         compare_section(R, args.compare_dir)))
    for i, (title, body) in enumerate(sections, 1):
        add(f"\n---\n\n## {i}. {title.upper()}\n\n{body}\n")

    out.write_text("\n".join(s), encoding="utf-8", newline="\n")
    print(f"Escrito {out} ({len(sections)} secciones, {len(df):,} filas)")


def _c05(C):
    d = read(C / "c05_gender_name_validation.csv")
    if d is None:
        return "_Not available._"
    ok = d[d.name_gender.isin(["male", "female"])]
    ct = pd.crosstab(ok.name_gender, ok.voice_gender)
    acc = (ok.name_gender == ok.voice_gender).mean()
    return (f"Identified speakers with a gendered given name: {len(ok)}; agreement between "
            f"the voice-based gender (after the corrections in `config/gender_fixes.csv`) and "
            f"the given name: {acc:.1%}. Rows: given-name gender; columns: voice gender.\n\n" +
            table(ct, index=True))


if __name__ == "__main__":
    main()
