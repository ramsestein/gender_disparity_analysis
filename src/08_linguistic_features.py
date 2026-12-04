#!/usr/bin/env python3
"""
Script 8: Variables lingüísticas, pragmáticas y afectivas  (final_reports/csv_cleaned)

Añade 20 columnas a cada CSV generado por 07_clean_reports.py:

  is_question, num_imperatives, has_hedge, has_apology, has_courtesy,
  has_agreement, has_disagreement, has_title, has_vulnerability,
  is_backchannel, latency_s, interruption_success, echoing_score,
  is_mansplaining, has_attribution, sentiment, emotion, wpm,
  lexical_diversity, word_count

Definiciones operativas (todas se calculan por sesión, fila a fila):

  Análisis con spaCy (en_core_web_lg) sobre el texto EN MINÚSCULAS:
    word_count        nº de tokens de spaCy (incluye signos de puntuación).
    wpm               word_count / duration * 60, redondeado a 2 decimales.
    lexical_diversity 1.0 si word_count <= 5; si no, nº de lemas distintos de
                      tokens que no son stopword ni puntuación / word_count
                      (4 decimales).
    is_question       el texto contiene '?' o su primer token es una de
                      QUESTION_WORDS.
    num_imperatives   nº de oraciones cuyo primer token tiene etiqueta VB, no
                      es auxiliar (dep aux/auxpass) y no es el verbo "be".
    echoing_score     proporción de los lemas de contenido (NOUN, PROPN, ADJ;
                      sin stopwords) de la intervención anterior que reaparecen
                      en la actual: |actual ∩ anterior| / |anterior|
                      (3 decimales; 0 en la primera fila o si la anterior no
                      tiene lemas de contenido).

  Diccionarios (sobre el texto en minúsculas; por defecto como palabras
  completas, ver --match más abajo):
    has_hedge, has_apology, has_courtesy, has_agreement, has_disagreement,
    has_title, has_vulnerability  ->  listas HEDGES, APOLOGY, ...
    has_attribution   has_title o alguna expresión de ATTRIBUTION.
    is_backchannel    word_count <= 2 y alguna expresión de BACKCHANNEL.

  Dinámica de turnos:
    latency_s             start_time - end_time de la fila anterior
                          (2 decimales; 0 en la primera fila).
    interruption_success  interrupts_previous y duration > 2 s.
    is_mansplaining       intervención de un hombre justo después de una mujer,
                          la anterior dura < 10 s, la actual > 15 s, y la actual
                          contiene un marcador de desacuerdo/corrección
                          (has_disagreement o "basically").

  Afecto (pysentimiento, modelos BERTweet en inglés, sobre el texto ORIGINAL):
    sentiment   POS / NEU / NEG   (finiteautomata/bertweet-base-sentiment-analysis)
    emotion     others / joy / sadness / anger / surprise / disgust / fear
                (finiteautomata/bertweet-base-emotion-analysis)

Nota sobre los diccionarios: este script reconstruye el paso original, cuyo
código no se conservó. Las reglas y listas se infirieron contrastándolas con
los CSV de final_reports/csv_cleaned de la versión original del estudio; con
--match substring reproducen el 100 % de los valores de las 20 columnas en las
12.138 intervenciones. Términos del diccionario original que nunca aparecen en
el corpus, o que solo aparecen junto a otro término de la lista, no se pueden
recuperar y no cambian ningún resultado.

Entorno con el que se validó: spaCy 3.8.11 + en_core_web_lg 3.8.0,
pysentimiento 0.7.3, transformers 4.57.6, pandas 2.2.3 (ver requirements_nlp.txt).

Búsqueda en los diccionarios (--match):
    word       (por defecto) cada expresión debe aparecer como palabra(s)
               completa(s): no puede haber letras o dígitos pegados antes o
               después. Evita coincidencias como "but" en "contribute" o
               "agree" en "disagree". Por eso las listas incluyen también los
               plurales de los títulos y "agreed"/"agreement".
    substring  regla de la versión original del estudio: la expresión puede
               aparecer dentro de otra palabra ("probably" en "improbably").
               Con esta opción el script reproduce byte a byte el csv_cleaned
               original (los plurales y formas añadidas son subcadenas de
               términos que ya estaban y no cambian nada).

Uso:
    python src/08_linguistic_features.py                    # modifica csv_cleaned en el sitio
    python src/08_linguistic_features.py --output-dir otra/carpeta
    python src/08_linguistic_features.py --match substring  # versión original
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# pysentimiento usa el Trainer de transformers: evitar que intente iniciar wandb
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")

BASE_COLS = [
    "intervention_id", "start_time", "end_time", "duration", "speaker",
    "gender", "gender_confidence", "text", "has_overlap", "overlap_duration",
    "interrupts_previous", "interrupted_by_next", "turn_number",
]
FEATURE_COLS = [
    "is_question", "num_imperatives", "has_hedge", "has_apology",
    "has_courtesy", "has_agreement", "has_disagreement", "has_title",
    "has_vulnerability", "is_backchannel", "latency_s", "interruption_success",
    "echoing_score", "is_mansplaining", "has_attribution", "sentiment",
    "emotion", "wpm", "lexical_diversity", "word_count",
]

# --------------------------------------------------------------------------
# Diccionarios (subcadenas, texto en minúsculas)
# --------------------------------------------------------------------------
QUESTION_WORDS = {
    "what", "who", "when", "where", "why", "how", "which",
    "is", "are", "do", "does", "did", "can",
}

HEDGES = [
    "i think", "maybe", "perhaps", "probably", "possibly", "sort of",
    "kind of", "somewhat", "about", "quite", "might", "around", "could be",
    "i guess", "usually", "basically", "almost", "likely", "i believe",
    "rather", "tend to", "it seems", "in my opinion", "i feel",
    "to be honest", "broadly", "i suspect", "pretty much", "i suppose",
    "generally", "roughly", "i assume", "virtually", "to my knowledge",
]

APOLOGY = [
    "sorry", "i apologize", "excuse me", "forgive", "apologies", "mistake",
    "i'm afraid", "oops", "my fault", "regret",
]

COURTESY = [
    "please", "thank you", "thanks", "kindly", "appreciate",
    "if you don't mind", "if i may", "my pleasure", "no problem", "gladly",
    "with all due respect",
]

AGREEMENT = [
    "agree", "absolutely", "exactly", "that's right", "good point",
    "you're right", "right", "definitely", "indeed", "correct", "precisely",
    "fair enough", "spot on", "concur",
    # formas que la búsqueda por palabra completa no cubre con "agree"
    "agreed", "agreement",
]

DISAGREEMENT = [
    "disagree", "however", "but", "not necessarily", "actually", "rather",
    "although", "instead", "despite", "on the other hand", "contrary",
    "i am not sure",
]

TITLES = [
    "doctor", "dr.", "professor", "prof.", "colleague", "expert",
    "associate", "specialist", "sir", "fellow", "director", "dean", "madam",
    "chairman",
    # plurales que la búsqueda por palabra completa no cubre con el singular
    "colleagues", "doctors", "experts", "professors", "specialists",
    "fellows", "directors", "associates",
]

VULNERABILITY = [
    "i'm not sure", "i am not sure", "i don't know", "hard to say",
    "not certain", "i cannot say",
]

# has_attribution = has_title o alguna de estas expresiones
ATTRIBUTION = ["as you said", "as mentioned"]

# is_backchannel = word_count <= 2 y alguna de estas expresiones
BACKCHANNEL = ["okay", "yeah", "right", "i see", "sure", "mhm"]
BACKCHANNEL_MAX_TOKENS = 2

# Marcadores de corrección para is_mansplaining (además de has_disagreement)
CORRECTION = ["basically"]

INTERRUPTION_SUCCESS_MIN_S = 2.0   # el que interrumpe mantiene el turno > 2 s
MANSPLAIN_PREV_MAX_S = 10.0        # intervención previa (mujer) < 10 s
MANSPLAIN_CUR_MIN_S = 15.0         # intervención actual (hombre) > 15 s
SHORT_TEXT_TOKENS = 5              # lexical_diversity = 1.0 si word_count <= 5

CONTENT_POS = {"NOUN", "PROPN", "ADJ"}


MATCH_MODES = ("substring", "word")


def make_matcher(terms, match="substring"):
    """Devuelve una función texto -> bool para una lista de expresiones.

    substring: la expresión puede aparecer dentro de otra palabra (regla original;
               "but" también encaja en "contribute").
    word:      la expresión debe aparecer como palabra(s) completa(s): ni antes ni
               después puede haber una letra o dígito ("but" no encaja en
               "contribute", "colleague" tampoco en "colleagues").
    """
    if match == "substring":
        return lambda text: any(term in text for term in terms)
    if match == "word":
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, terms)) + r")(?!\w)")
        return lambda text: pattern.search(text) is not None
    raise ValueError(f"match debe ser uno de {MATCH_MODES}: {match!r}")


def load_models():
    import spacy
    from pysentimiento import create_analyzer

    nlp = spacy.load("en_core_web_lg")
    sentiment = create_analyzer(task="sentiment", lang="en")
    emotion = create_analyzer(task="emotion", lang="en")
    return nlp, sentiment, emotion


def add_features(df, nlp, sentiment_analyzer, emotion_analyzer, match="substring"):
    missing = [c for c in BASE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"faltan columnas de 07_clean_reports.py: {missing}")
    df = df[BASE_COLS].copy()

    text = df["text"].fillna("").astype(str)
    lower = text.str.lower()
    docs = list(nlp.pipe(lower.tolist(), batch_size=256))

    # --- spaCy ---------------------------------------------------------------
    word_count = np.array([len(d) for d in docs])
    lexdiv, n_imp, is_q, content = [], [], [], []
    for doc in docs:
        wc = len(doc)  # int de Python: round() de Python, no el de numpy (difieren en empates)
        if wc <= SHORT_TEXT_TOKENS:
            lexdiv.append(1.0)
        else:
            lemmas = {t.lemma_ for t in doc if not t.is_stop and not t.is_punct}
            lexdiv.append(round(len(lemmas) / wc, 4))

        n_imp.append(sum(
            1 for sent in doc.sents
            if sent[0].tag_ == "VB"
            and sent[0].dep_ not in ("aux", "auxpass")
            and sent[0].lemma_ != "be"
        ))

        is_q.append("?" in doc.text or (len(doc) > 0 and doc[0].lower_ in QUESTION_WORDS))
        content.append({t.lemma_ for t in doc if t.pos_ in CONTENT_POS and not t.is_stop})

    echo = [0.0]
    for prev, cur in zip(content[:-1], content[1:]):
        echo.append(round(len(cur & prev) / len(prev), 3) if prev else 0.0)

    # --- diccionarios ----------------------------------------------------------
    has = {name: lower.map(make_matcher(terms, match))
           for name, terms in [
               ("has_hedge", HEDGES), ("has_apology", APOLOGY),
               ("has_courtesy", COURTESY), ("has_agreement", AGREEMENT),
               ("has_disagreement", DISAGREEMENT), ("has_title", TITLES),
               ("has_vulnerability", VULNERABILITY),
           ]}
    has_attribution = has["has_title"] | lower.map(make_matcher(ATTRIBUTION, match))
    is_backchannel = (word_count <= BACKCHANNEL_MAX_TOKENS) & lower.map(
        make_matcher(BACKCHANNEL, match)).values

    # --- dinámica de turnos ----------------------------------------------------
    latency = (df["start_time"] - df["end_time"].shift()).round(2).fillna(0.0)
    interruption_success = df["interrupts_previous"].astype(bool) & (
        df["duration"] > INTERRUPTION_SUCCESS_MIN_S)

    correction = has["has_disagreement"] | lower.map(make_matcher(CORRECTION, match))
    is_mansplaining = (
        (df["gender"] == "male")
        & (df["gender"].shift() == "female")
        & (df["duration"].shift() < MANSPLAIN_PREV_MAX_S)
        & (df["duration"] > MANSPLAIN_CUR_MIN_S)
        & correction
    )

    # --- afecto (texto original) ---------------------------------------------
    texts = text.tolist()
    sentiment = [r.output for r in sentiment_analyzer.predict(texts)]
    emotion = [r.output for r in emotion_analyzer.predict(texts)]

    features = {
        "is_question": is_q,
        "num_imperatives": n_imp,
        **has,
        "is_backchannel": is_backchannel,
        "latency_s": latency,
        "interruption_success": interruption_success,
        "echoing_score": echo,
        "is_mansplaining": is_mansplaining,
        "has_attribution": has_attribution,
        "sentiment": sentiment,
        "emotion": emotion,
        "wpm": np.round(word_count / df["duration"].values * 60, 2),
        "lexical_diversity": lexdiv,
        "word_count": word_count,
    }
    for col in FEATURE_COLS:
        df[col] = features[col]
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input-dir", default="final_reports/csv_cleaned",
                        help="CSV de 07_clean_reports.py (por defecto: final_reports/csv_cleaned)")
    parser.add_argument("--output-dir", default=None,
                        help="destino (por defecto: sobrescribe los CSV de entrada)")
    parser.add_argument("--match", choices=MATCH_MODES, default="word",
                        help="cómo se buscan las expresiones de los diccionarios: "
                             "word (palabras completas, por defecto) o substring "
                             "(regla de la versión original del estudio)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir
    files = sorted(input_dir.glob("*_report.csv"))
    if not files:
        sys.exit(f"No se encontraron *_report.csv en {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SCRIPT 8: VARIABLES LINGÜÍSTICAS")
    print("=" * 70)
    print(f"Entrada: {input_dir.resolve()}")
    print(f"Salida:  {output_dir.resolve()}")
    print(f"Diccionarios: búsqueda por {'subcadena' if args.match == 'substring' else 'palabra completa'}")
    print("Cargando spaCy (en_core_web_lg) y pysentimiento...")
    nlp, sentiment_analyzer, emotion_analyzer = load_models()
    print("-" * 70)

    total = 0
    for i, path in enumerate(files, 1):
        # round_trip: no alterar los decimales de duration/start/end al reescribir
        df = pd.read_csv(path, float_precision="round_trip")
        out = add_features(df, nlp, sentiment_analyzer, emotion_analyzer, match=args.match)
        out.to_csv(output_dir / path.name, index=False)
        total += len(out)
        print(f"  [{i}/{len(files)}] {path.name[:60]:60s} {len(out):5d} filas")

    print("-" * 70)
    print(f"Sesiones: {len(files)} | intervenciones: {total}")


if __name__ == "__main__":
    main()
