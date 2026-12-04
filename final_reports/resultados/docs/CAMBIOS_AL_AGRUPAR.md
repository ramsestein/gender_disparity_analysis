# Cambios al agrupar intervenciones consecutivas del mismo hablante

**Fecha:** 2026-12-03
**Objeto:** Comparación entre el análisis original (intervenciones/segmentos sin agrupar, `csv_cleaned`) y el nuevo análisis (turnos agrupados, `csv_merged`).
**Regla aplicada:** si un registro tiene como siguiente registro al mismo `speaker`, ambos se fusionan en un único turno.
**Actualización:** ambos análisis (intervenciones y turnos) se han re-ejecutado con el código actual, en el que los marcadores de diccionario (hedge, acuerdo, desacuerdo, cortesía, disculpa, título, atribución, backchannel y vulnerabilidad) se detectan por palabra completa en lugar de por subcadena, y con las correcciones de género por validación del nombre de pila aplicadas en ambos.

---

## Resumen ejecutivo

Agrupar las intervenciones consecutivas del mismo hablante reduce el número de registros de **12.138 → 4.381 (−63,9 %)**, sin alterar:

- El número de **sesiones** (75).
- El número de **usuarios únicos** (652: 401 hombres, 251 mujeres).
- El **tiempo total de habla** (149.667 s ≈ 41,6 h) ni la **duración total media por usuario** (229,6 s).

El cambio de granularidad (de *segmento* a *turno*) tiene consecuencias importantes y **desiguales** según el tipo de variable:

| Dimensión | Impacto |
|---|---|
| Duración / palabras / turnos | Cambio de escala (turnos ~3× más largos y ~3× menos numerosos) |
| Variables categóricas (hedge, pregunta, desacuerdo…) | Se agregan como **proporción** de segmentos del turno → tasas comparables a las originales |
| **Segregación discursiva (Markov)** | **El efecto casi desaparece** (ver §4) |
| Efectos de género (Bayesiano) | Se mantienen (el desacuerdo conserva la dirección F>M) |
| Nivel de usuario | Mismo N, mismas duraciones totales, distinta cuenta de intervenciones |

---

## Quién habla, quién es interrumpido y la actitud por género

### A. ¿Quién habla más? → **NO cambia**

| Métrica | Antes | Después |
|---|---:|---:|
| Tiempo total hombres | 25,5 h | 25,5 h |
| Tiempo total mujeres | 16,1 h | 16,1 h |
| Duración media por usuario (H / M) | 229 s / 230 s | 229 s / 230 s |

Los hombres hablan ~61 % del tiempo total y las mujeres ~39 %. Agrupar **no cambia ni un minuto**: la duración se suma, así que el reparto del tiempo de palabra es el mismo antes y después. (Las palabras son ~285.000 para hombres y ~178.000 para mujeres, también estables.)

### B. ¿Quién es más interrumpido? → **NO cambia la brecha**

| Métrica | H antes | M antes | H después | M después |
|---|---:|---:|---:|---:|
| % registros interrumpidos (`interrupted_by_next`) | 4,02 | 4,61 | 9,27 | 9,84 |
| % interrumpido a nivel de usuario | 4,5 | 4,7 | 6,2 | 6,9 |
| % que interrumpe (nivel usuario) | 3,0 | 4,0 | 6,4 | 7,2 |

Las **mujeres son más interrumpidas** que los hombres, y esa brecha (~0,6 puntos) se mantiene **igual** tras agrupar. Lo único que cambia es la cifra absoluta (se duplica) porque ahora se mide por turno y no por segmento.

> **Conclusión:** la respuesta a "¿quién es más interrumpido?" es **robusta**: las mujeres, algo más que los hombres, tanto antes como después.

### C. Actitud por género → **se mantiene**

Los marcadores de actitud se agregan como **proporción de segmentos del turno** que contienen el marcador (no como "contiene al menos uno"). Así la tasa es comparable a la del análisis original.

Porcentaje por usuario (nivel usuario):

| Marcador | H antes | M antes | H después | M después | ¿Qué pasa? |
|---|---:|---:|---:|---:|---|
| Hedge | 39,6 | 46,7 | 40,4 | 47,1 | Mujeres más; se mantiene |
| Desacuerdo | 28,0 | 33,0 | 28,9 | 33,2 | Mujeres más; se mantiene |
| Acuerdo | 11,9 | 12,8 | 13,0 | 13,5 | Mujeres algo más; se mantiene |
| Cortesía | 11,9 | 10,1 | 13,5 | 10,6 | Hombres más; se mantiene |
| Disculpa | 2,4 | 2,3 | 2,7 | 2,5 | Empate; se mantiene |
| Pregunta | 23,8 | 20,6 | 24,2 | 21,0 | Hombres más; se mantiene |
| Mansplaining | 3,0 | 0,0 | 3,5 | 0,0 | Solo hombres (salvo 1 caso); se mantiene |

**Conclusión:** con la agregación proporcional, **la actitud por género no cambia** al agrupar: las mujeres siguen con más hedge, desacuerdo y acuerdo; los hombres con más cortesía y preguntas; y el mansplaining sigue siendo exclusivo de hombres (salvo un caso femenino debido a una corrección de género).

---

## 1. Volumen de datos y distribución por género

| Métrica | Antes | Después |
|---|---:|---:|
| Registros (intervenciones) | 12.138 | 4.381 |
| Registros femeninos | 4.421 (36,4 %) | 1.707 (39,0 %) |
| Registros masculinos | 7.717 (63,6 %) | 2.674 (61,0 %) |

Los registros masculinos se reducen proporcionalmente un poco más (−65,3 %) que los femeninos (−61,4 %), lo que indica que el habla masculina estaba más fragmentada en segmentos consecutivos. Esto significa que las mujeres hacen un discurso más compacto que los hombres. Al agruparlo esto se pierde porque el discurso es un todo.

---

## 2. Variables continuas por género

| Variable | M antes | M después | F antes | F después |
|---|---:|---:|---:|---:|
| Duración (s) | 11,90 | 34,35 | 13,08 | 33,87 |
| Palabras | 36,89 | 106,46 | 40,25 | 104,25 |
| Diversidad léxica (TTR) | 0,421 | 0,359 | 0,405 | 0,355 |
| Velocidad (wpm) | 210,48 | 214,62 | 212,74 | 217,83 |
| Latencia (s) | 1,16 | 1,18 | 1,23 | 1,07 |
| Echoing score | 0,066 | 0,066 | 0,071 | 0,072 |

Observaciones:

- **Duración y palabras** casi se triplican (un turno = varios segmentos).
- **Diversidad léxica baja** (0,42 → 0,36): esperable, porque al unir texto repetido en un mismo turno, la proporción de palabras únicas desciende. 
- **wpm** prácticamente no cambia (se recalcula como palabras totales / tiempo total).
- **Echoing** no cambia: es una media que se conserva al agrupar.
- **Latencia** ahora mide solo el hueco *entre hablantes* (el primer segmento de cada turno), no los micro-huecos intra-turno.

---

## 3. Variables categóricas: proporción de segmentos por turno

Los marcadores de actitud se agregan como **proporción** de segmentos del turno que contienen el marcador. Las columnas estructurales (solapamiento e interrupciones) se recalculan sobre los límites de turno y siguen siendo binarias.

| Variable (% de registros) | M antes | M después | F antes | F después |
|---|---:|---:|---:|---:|
| Es pregunta (`is_question`) | 18,80 | 22,66 | 18,57 | 21,15 |
| Hedge | 33,94 | 38,93 | 34,99 | 40,63 |
| Acuerdo | 9,72 | 13,04 | 9,61 | 12,71 |
| Desacuerdo | 23,35 | 27,86 | 26,19 | 29,42 |
| Disculpa | 1,11 | 1,74 | 1,22 | 1,69 |
| Cortesía | 6,62 | 10,06 | 6,47 | 9,06 |
| Solapamiento | 4,17 | 9,27 | 4,98 | 9,84 |
| Interrumpe al anterior | 2,89 | 9,05 | 3,55 | 10,19 |

Las tasas de actitud se mantienen **próximas a las originales** (ligeramente superiores por el re-pesado por turno) y las brechas de género conservan su dirección, salvo en disculpa, donde la diferencia es mínima (≤0,11 puntos) y cambia de signo. Solapamiento e interrupciones suben porque se miden por turno y no por segmento.

---

## 4. Turnos y segregación discursiva (hallazgo clave)

| Métrica | Antes | Después |
|---|---:|---:|
| Transiciones de turno | 12.063 | 4.306 |
| P(M\|M) | 85,6 % | 57,9 % |
| P(F\|F) | 74,9 % | 34,1 % |
| χ² vs. aleatorio | 4.404,4 | 27,3 |
| Exceso de auto-seguimiento | **+0,280** | **−0,038** |

El hallazgo original de **segregación discursiva** (P(M\|M)=0,856, "los hombres encadenan turnos entre sí") **se desvanece casi por completo** al agrupar.

---

## 5. Interrupciones

| Métrica | Antes | Después |
|---|---:|---:|
| Interrupciones emitidas (`interrupts_previous`) | 380 | 416 |
| Matriz de interrupciones | — | F→F=40, F→M=134, M→F=128, M→M=114 |

El número de interrupciones es **similar** (380 vs. 416), porque una interrupción ocurre en el *borde* entre hablantes, y agrupar no duplica esos bordes. La diferencia se debe a que en el nuevo flujo las interrupciones se recalcularon sobre los límites de turno fusionados.

En la red de interrupciones (datos agrupados), χ² = 36,4 (p < 0,0001), indicando que las interrupciones entre géneros no son proporcionales a la presencia de cada género. 

---

## 6. Nivel de usuario

| Métrica | Antes | Después |
|---|---:|---:|
| Usuarios únicos | 652 | 652 |
| Intervenciones por usuario (media) | 18,6 | 6,7 |
| Duración total por usuario (media) | 229,6 s | 229,6 s |

Como la duración se **suma**, el tiempo total de cada usuario se conserva exactamente. Lo único que cambia es el *número* de intervenciones por usuario (un mismo discurso largo pasa de contar como muchos segmentos a contar como un solo turno). Esto afecta a variables derivadas como `n_interventions`, `std_duration` y a cualquier tasa calculada "por intervención".

---

## 7. Efectos de género (estimación bayesiana, E[δ_M−F])

| Outcome | Antes (E[δ], HDI) | Después (E[δ], HDI) |
|---|---|---|
| Mansplaining (M>F) | +0,029 [+0,020; +0,038] | **+0,035** [+0,025; +0,044] |
| Hedge (F>M) | −0,070 [−0,096; −0,044] | **−0,066** [−0,093; −0,039] |
| Diversidad léxica (M>F) | +0,043 [+0,032; +0,055] | **+0,020** [+0,010; +0,031] |
| Desacuerdo (F>M) | −0,049 [−0,075; −0,023] | **−0,041** [−0,068; −0,015] |
| Ser interrumpido | −0,001 [−0,011; +0,009] | −0,006 [−0,020; +0,007] |

Cambios relevantes (con la agregación proporcional):

- **Mansplaining** se mantiene y se refuerza ligeramente (+0,029 → +0,035).
- **Hedge** se mantiene (F>M, decisivo).
- **Diversidad léxica** se reduce a la mitad (sigue decisivo).
- **Desacuerdo** **conserva la dirección F>M** (antes −0,049; después −0,041).
- **Ser interrumpido** sigue no concluyente.

---

## 8. Modelos predictivos (AUC)

| Modelo | Outcome | Antes | Después |
|---|---|---:|---:|
| CART | Mansplaining | 0,834 | 0,862 |
| GBM | Mansplaining | 0,854 | 0,867 |
| CART | Ser interrumpida (F) | 0,960 | 0,978 |
| GBM | Ser interrumpida (F) | 0,972 | 0,953 |

*Nota:* La capacidad predictiva se mantiene en el mismo rango.

---

## 9. Qué NO cambia

- 75 sesiones; 652 usuarios (401 M / 251 F).
- Tiempo total de habla (149.667 s) y duración total media por usuario (229,6 s).
- `speaker` IDs y `gender` por hablante.
- La estructura de las 33 columnas del dataset.
- Echoing score y wpm (prácticamente).

---

## Conclusiones e implicaciones

1. **La granularidad importa.** Las mujeres hacen un discurso más compacto que los hombres. Al agruparlo esto se pierde porque el discurso es un todo.
2. **La segregación discursiva (Markov) era un artefacto** de contar segmentos intra-turno como turnos. Es el cambio de conclusión más importante.
3. **Las tasas categóricas sí son comparables** entre versiones: se agregan como proporción de segmentos del turno, así que mantienen la escala del original.
4. **El nivel de usuario es robusto**: los efectos medidos a nivel de usuario (mansplaining, hedge, desacuerdo, diversidad léxica) conservan su dirección al agrupar con la agregación proporcional.
5. La regla de agregación de actitud es la **proporción** de segmentos del turno con el marcador (no "contiene al menos uno"), que es la que hace comparable el análisis agrupado con el original.
6. La agregación no altera ninguna conclusión de género importante; solo elimina una conclusión que estaba mal (la segregación) y deja el resto prácticamente igual, con la ventaja de que ahora cada "turno" es una intervención real de una persona, no un trozo de audio.

---

## Limitaciones y notas metodológicas

- **`lexical_diversity`**: se agregó como media ponderada por `word_count`.
- **Columnas estructurales** (`has_overlap`, `interrupts_previous`, `interrupted_by_next`, `latency_s`, `overlap_duration`, `turn_number`, `intervention_id`) se **recalcularon** sobre los límites de turno, no se agregaron.
- **Booleanas de actitud**: agregadas por **proporción** (media). Las estructurales (solapamiento/interrupciones) se recalculan como 0/1.
