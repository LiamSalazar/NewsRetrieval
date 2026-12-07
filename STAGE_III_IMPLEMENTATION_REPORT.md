# Informe técnico de implementación de la Etapa III

## 1. Resumen ejecutivo

Se verificaron los datos y baselines históricos, se construyó un índice E5 sobre las 2,000 noticias y se evaluaron las 15 consultas oficiales. El nDCG@10 global pasó de 0.334886 a 0.472203 y el MRR de 0.576296 a 0.761376. Cuatro consultas perdieron nDCG@10.

La auditoría de datos, la recuperación, el ajuste supervisado y la aplicación completaron los bloques 0–5. Se ejecutaron FT01 y FT02. La selección por dev fijó FT02, que se reajustó con 1,700 noticias y produjo 300 predicciones de test antes de construir la comparación histórica. El usuario incorporó el [enunciado oficial](01_news_Stage_III.pdf) durante la ejecución. Se leyeron sus cinco páginas y se contrastaron las secciones 1–13 con la implementación y las evidencias disponibles.

## 2. Arquitectura

| Componente | Responsabilidad |
|---|---|
| `stage3/common.py` | Rutas, revisiones, formato de entrada, particiones, escrituras atómicas y metadatos |
| `stage3/audit.py` | Integridad, baselines, entorno y auditoría de longitudes |
| `stage3/semantic_retrieval.py` | Tokenización, chunking, embeddings E5 y búsqueda coseno persistida |
| `stage3/evaluate_retrieval.py` | Rankings, métricas del evaluador histórico, comparación y cobertura |
| `stage3/train_transformer.py` | Preparación, ajuste, estados reanudables, selección por dev y reajuste |
| `stage3/evaluate_classifier.py` | Inferencia oficial, comparación por documento, métricas y recibo |
| `stage3/analyze_cases.py` | Relación entre observaciones cualitativas y evidencia |
| `stage3/inference.py` | Carga diferida, búsqueda, clasificación y tablas de la CLI |
| `main.py` | Argumentos y submenú de Etapa III agregados a la interfaz existente |
| `test_stage3.py` | Validación de datos, experimentos, artefactos y comandos |
| `README.md`, `requirements-stage3.txt`, `.gitignore` | Operación, entorno aislado y exclusión de pesos locales |

La evaluación de recuperación llama directamente a `evaluation.calculate_metrics`. La clasificación reutiliza `train_classifier.aggregate_metrics` y las predicciones guardadas de `EXP_A_046`. La aplicación lee las salidas sin entrenar. Los artefactos nuevos están en [results/stage3](results/stage3).

## 3. Recuperación semántica

Se ejecutó `intfloat/multilingual-e5-small` en revisión `614241f622f53c4eeff9890bdc4f31cfecc418b3`. Se eligió por su entrenamiento para recuperación, pooling documentado y dimensión 384. El modelo permaneció en evaluación, con pesos congelados e inferencia sin gradientes. La entrada fue `description/body` con limpieza de espacios en extremos, el mismo campo histórico. `body_1_tfidf` es la configuración principal de Etapa I y lidera nDCG@10 y F1@10 globales entre las doce variantes, además de liderar el MRR entre variantes de cuerpo. [Ficha oficial E5](https://huggingface.co/intfloat/multilingual-e5-small)

El tokenizador `XLMRobertaTokenizerFast` codifica cada documento con `passage: ` y cada consulta con `query: `. Se separa la secuencia de IDs del prefijo a partir de la tokenización completa. En cada ventana se insertan prefijo y tokens especiales. Así se conservan los tokens de contenido sin decodificación ni retokenización de los cortes. Los fragmentos usan como máximo 448 tokens de contenido, solapan 64 y cubren el cuerpo completo, incluidos documentos muy largos. Los documentos vacíos usarían solo el prefijo, aunque se observó un total de cero. Las consultas libres demasiado largas se recortan por la derecha al máximo de 512 tokens incluyendo prefijo y tokens especiales.

Se promedian los estados ocultos sobre posiciones con máscara activa, se normaliza cada fragmento y se normaliza la media documental. Se obtiene una matriz FP32 de 2,000 × 384. El producto punto equivale al coseno. Los empates conservan el orden del corpus, como en la recuperación histórica. Se valida hash del corpus, IDs, orden, hashes de archivos, configuración y normas antes de cargar el índice.

| Auditoría E5 | Valor |
|---|---:|
| Tiempo medido en CPU | 225.19 s |
| Longitud media de contenido | 443.23 |
| Mediana | 341 |
| P25 / P75 | 222.75 / 521.50 |
| P90 / P95 / P99 | 781 / 1,032.10 / 2,549.11 |
| Máximo | 7,341 |
| Entradas completas que exceden 512 | 519 |
| Documentos de uno o varios chunks | 1,345 / 655 |
| Chunks totales | 3,069 |

La distribución completa está en [embedding_metadata.json](results/stage3/embedding_metadata.json) y la longitud por noticia en [embedding_chunk_audit.tsv](results/stage3/embedding_chunk_audit.tsv). La evaluación usa relevancia positiva para P@10, R@10, F1@10 y RR. nDCG usa ganancia (2^{rel}-1), descuento logarítmico e ideal de Etapa I. MRR promedia los RR.

| Dificultad | Método | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| Global | TF-IDF | .3200 | .1717 | .2185 | .5763 | .3349 |
| Global | E5 | .4467 | .2183 | .2873 | .7614 | .4722 |
| Easy | TF-IDF | .5200 | .2575 | .3364 | .9000 | .5750 |
| Easy | E5 | .5600 | .2735 | .3601 | 1.0000 | .6070 |
| Medium | TF-IDF | .3000 | .1638 | .2077 | .5667 | .2919 |
| Medium | E5 | .4400 | .2091 | .2777 | .7333 | .4738 |
| Hard | TF-IDF | .1400 | .0937 | .1114 | .2622 | .1378 |
| Hard | E5 | .3400 | .1724 | .2241 | .5508 | .3358 |

| Consulta | nDCG@10 TF-IDF | nDCG@10 E5 |
|---|---:|---:|
| Q01 | .943 | .743 |
| Q02 | .205 | .664 |
| Q03 | .000 | .206 |
| Q04 | .680 | .580 |
| Q05 | .328 | .378 |
| Q06 | .503 | .388 |
| Q07 | .305 | .469 |
| Q08 | .139 | .078 |
| Q09 | .000 | .066 |
| Q10 | .451 | .477 |
| Q11 | .370 | .373 |
| Q12 | .120 | .240 |
| Q13 | .495 | .765 |
| Q14 | .418 | .875 |
| Q15 | .066 | .778 |

Las cinco métricas por consulta y deltas agregados están en [retrieval_comparison.tsv](results/stage3/retrieval_comparison.tsv) y [retrieval_averages.tsv](results/stage3/retrieval_averages.tsv).

- **Q03, mejora.** TF-IDF dio primero una noticia sobre el mercado internacional de vigilancia cuyo cuerpo contiene «international exchange». E5 rescató tres positivos relacionados con el comercio, como la reanudación de las negociaciones de Doha en el puesto 8.
- **Q08, deterioro.** El litigio de vigilancia que E5 puso primero comparte el tema de los derechos. El artículo sobre el uso de la camiseta 24 en Brasil, positivo de grado 2, quedó sexto. TF-IDF había recuperado en segundo lugar las visas humanitarias a futbolistas iraníes.
- **Q10, estabilidad parcial.** Ambos métodos recuperaron tres positivos y empezaron con uno de grado 2. P@10, R@10, F1@10 y RR empataron. E5 adelantó la sanción por manipulación de pelota del puesto 10 al 1 y cambió qué noticias recuperó. nDCG subió ligeramente. Ninguna consulta empató en todas las métricas.
- **Q15, mejora.** E5 recuperó siete positivos, incluido un litigio por vigilancia en redes sociales que quedó primero. TF-IDF solo recuperó uno, la entrevista a Danny O’Brien de EFF en puesto 9.

La evidencia con IDs, posiciones, títulos y fragmentos está en [retrieval_case_analysis.tsv](results/stage3/retrieval_case_analysis.tsv). La revisión analítica del agente amplió la referencia de 303 a 306 positivos mediante la propagación del mismo juicio entre las tres consultas equivalentes. Se evaluaron 39 combinaciones necesidad–documento: 38 irrelevantes y una parcialmente relevante. Los 48 pares que faltaban en E5 ya tienen juicio explícito; los 150 resultados de cada método están cubiertos. La revisión no constituye aprobación humana y el pool no es exhaustivo.

## 4. Fine-tuning

Encoder `distilbert/distilbert-base-uncased` en revisión `12040accade4e8a0f71eabdb258fecc2e7e948be`, seleccionado por el corpus en inglés y su arquitectura de seis capas. Se carga con `AutoModelForSequenceClassification`. El orden semántico de las clases es deportes=0, finanzas=1 y tecnologia=2. Se comprobó que coincide con `classes_` del pipeline definitivo de Etapa II. Los textos se contrastaron fila por fila con el título más cuerpo del corpus. La etiqueta solo se pasa como objetivo separado. [Ficha oficial DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased)

| Parámetro | FT01 | FT02 |
|---|---:|---:|
| Learning rate | 0.00002 | 0.00003 |
| Épocas | 3 | 3 |
| Batch físico / acumulación / nominal efectivo | 4 / 4 / 16 | 4 / 4 / 16 |
| Max length | 512 | 512 |
| Weight decay / warmup | 0.01 / 0.1 | 0.01 / 0.1 |
| Semilla | 0 | 0 |

La sección 9 del PDF sugiere dos épocas para FT01 y tres para FT02 como puntos de partida. Permite ajustar esos valores. Se conservan tres épocas en ambos ensayos para que el learning rate sea la única variable. El lote efectivo de 16 cae en el intervalo sugerido, con acumulación por memoria.

Se barajan IDs por época, se agrupan longitudes dentro de bloques barajados de 128 y se baraja el orden de lotes. El padding es dinámico en cada microlote. El último lote parcial usa la media ponderada por los ejemplos que contiene. AdamW aplica el decaimiento a los pesos que lo requieren, con warmup y caída lineal, y clipping L2 global de 1.0. La selección se basa en dev macro-F1 de la época 3. FT01 resuelve un empate exacto. El ganador se reajusta desde el checkpoint original con train+dev (1,700), antes de evaluar test. Los pesos iniciales y finales del encoder y la inicialización de la cabeza tienen huellas auditables por ejecución concluida.

| Partición | N | Mediana | Máximo | Truncados | Proporción | Tokens descartados |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,400 | 322.5 | 6,245 | 311 | 22.21% | 130,091 |
| Dev | 300 | 325.5 | 7,013 | 71 | 23.67% | 27,236 |
| Test | 300 | 314.5 | 4,282 | 73 | 24.33% | 27,325 |

Estos conteos incluyen tokens especiales. Las estadísticas de test sirven para integridad y documentación. El código solo construye ejemplos de evaluación final después de verificar el manifiesto y cargar el checkpoint definitivo. La [auditoría por registro](results/stage3/tokenization_audit.tsv), el [resumen de longitudes](results/stage3/tokenization_summary.json) y el [protocolo](results/stage3/fine_tuning_protocol.json) se guardaron antes de la evaluación oficial.

El equipo es un Intel i5-1155G7 de cuatro núcleos físicos y ocho hilos lógicos, con 15.4 GiB de RAM, Ubuntu/Linux 6.14 y gráficos integrados Iris Xe. PyTorch 2.7.1+cpu usa cuatro hilos y FP32. Transformers 4.53.3, NumPy 2.5.5 y scikit-learn 1.6.1. Sentence Transformers y Accelerate no son dependencias de este procedimiento. El [registro del entorno](results/stage3/environment_info.json) conserva revisiones y tiempos medidos. El SHA-256 de cada archivo de pesos de origen coincide con su LFS oficial. [Verificación de los pesos](results/stage3/pretrained_weight_integrity.json)

<!-- SUPERVISED_TRAINING_RESULTS -->
| Experimento | Loss train | Loss dev | Accuracy dev | Precision macro dev | Recall macro dev | F1 macro dev | Pasos | Tiempo s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT01 | 0.160327 | 0.278670 | 0.913333 | 0.912714 | 0.913333 | 0.912778 | 264 | 2232.78 |
| FT02 | 0.129793 | 0.284508 | 0.916667 | 0.916497 | 0.916667 | 0.916006 | 264 | 2324.13 |

Se eligió **FT02** por macro-F1 dev. El reajuste independiente efectuó 321 pasos sobre 1700 documentos en 2743.03 segundos. El encoder se actualizó en las tres ejecuciones, según las huellas de los pesos. [Experimentos](results/stage3/fine_tuning_experiments.tsv) [Selección](results/stage3/selection.json) [Reajuste](results/stage3/final_training.json) [Curva FT01](results/stage3/FT01_training.tsv) [Curva FT02](results/stage3/FT02_training.tsv) [Curva reajuste](results/stage3/FT02_refit_training.tsv)
<!-- END_SUPERVISED_TRAINING_RESULTS -->

## 5. Evaluación supervisada

El baseline histórico `EXP_A_046` usa LogisticRegression, `norm_2_stopwords`, `vec_tfidf_1_2`, C=5 y max_iter=2,000. Se verificaron los IDs y categorías reales para sus 300 predicciones dev y 300 test. En el export histórico test figura como `experiment_id=test`, y el metadato del modelo establece su correspondencia con `EXP_A_046`. Las métricas se recalcularon con los mismos criterios para ambos métodos.

<!-- SUPERVISED_TEST_RESULTS -->
| Partición | Modelo | Accuracy | Macro-precision | Macro-recall | Macro-F1 |
|---|---|---:|---:|---:|---:|
| dev | EXP_A_046 | 0.896667 | 0.896824 | 0.896667 | 0.896555 |
| dev | FT02 | 0.916667 | 0.916497 | 0.916667 | 0.916006 |
| dev | Δ DistilBERT vs. LR | 0.020000 | 0.019672 | 0.020000 | 0.019451 |
| test | EXP_A_046 | 0.893333 | 0.896010 | 0.893333 | 0.893738 |
| test | FT02 | 0.926667 | 0.927222 | 0.926667 | 0.926705 |
| test | Δ DistilBERT vs. LR | 0.033333 | 0.031212 | 0.033333 | 0.032967 |

### Resultados por clase en test

| Modelo | Clase | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| LogisticRegression | deportes | 0.989796 | 0.970000 | 0.979798 | 100 |
| LogisticRegression | finanzas | 0.881720 | 0.820000 | 0.849741 | 100 |
| LogisticRegression | tecnologia | 0.816514 | 0.890000 | 0.851675 | 100 |
| DistilBERT | deportes | 0.990000 | 0.990000 | 0.990000 | 100 |
| DistilBERT | finanzas | 0.916667 | 0.880000 | 0.897959 | 100 |
| DistilBERT | tecnologia | 0.875000 | 0.910000 | 0.892157 | 100 |

### Matrices de confusión en test

| Modelo | Real ↓ / Predicción → | deportes | finanzas | tecnologia |
|---|---|---:|---:|---:|
| LogisticRegression | deportes | 97 | 1 | 2 |
| LogisticRegression | finanzas | 0 | 82 | 18 |
| LogisticRegression | tecnologia | 1 | 10 | 89 |
| DistilBERT | deportes | 99 | 0 | 1 |
| DistilBERT | finanzas | 0 | 88 | 12 |
| DistilBERT | tecnologia | 1 | 8 | 91 |

En 264 noticias acertaron ambos modelos. DistilBERT corrigió 14, empeoró 4 y ambos fallaron en 18. Se revisaron 13 casos, entre ellos 10 errores de DistilBERT.

El mayor aumento de F1 ocurrió en finanzas (+0.0482), seguido de tecnologia (+0.0405) y deportes (+0.0102). Las confusiones de finanzas hacia tecnologia bajaron de 18 a 12 y las de tecnologia hacia finanzas bajaron de 10 a 8. Los cuatro deterioros individuales fueron noticias de tecnologia predichas como finanzas. La mejora agregada coexistió con errores nuevos.

- **Deterioro.** La oferta de Microsoft por Yahoo (`N670305048248b2a321d5`) y el litigio por empaquetar Windows en PCs HP (`N4a03397dca1285f3782f`) contienen abundantes señales financieras y regulatorias dentro de noticias de empresas tecnológicas. Ambos textos entraron completos.
- **Deterioro.** El título sobre una herramienta de IA para investigar actitudes frente a la violencia policial (`Na4befa98df45a78f3157`) da la única mención técnica. La descripción es breve y trata la violencia policial. La predicción finanzas queda sin explicación temática directa en el texto disponible.
- **Error compartido.** En la competencia internacional de robótica (`N5c27860756efdacda0bd`) aparecen medallas, equipos y «Robot Olympics». Se recortaron 461 tokens, pero la descripción de los robots aparece al comienzo. La terminología de competición es una hipótesis más concreta que atribuir el error al truncamiento.
- **Error compartido.** En el lanzamiento del iPad 2 (`N02e98008f6ddddadefbe`), los dos métodos predijeron tecnologia. La etiqueta es finanzas. Las especificaciones técnicas dominan el cuerpo, que también incluye previsión de ventas, precios y cotización al cierre. Se conservó la etiqueta histórica.
- **Mejora.** DistilBERT acertó la retirada de baterías Dell (`Nc83745a11e62c9b0d5a8`) como tecnologia y la pérdida de datos de tarjetas (`N19f6f7af1eb177cd8cd9`) como finanzas. Los textos contienen, respectivamente, una explicación de cortocircuito en portátiles y acciones de seguimiento crediticio tras la pérdida de una cinta de respaldo.

Las explicaciones se limitan a indicios del contenido. No se infieren causas internas del modelo. Pasaron 73 de 300 entradas por truncamiento, y en los casos breves la etiqueta puede depender de contexto ausente del extracto. Las tres clases tienen 100 ejemplos cada una en test.

[Predicciones](results/stage3/classification_predictions.tsv) [Comparación por documento](results/stage3/classification_document_comparison.tsv) [Análisis de casos](results/stage3/classification_error_analysis.tsv) [Recibo de test](results/stage3/official_test_receipt.json)
<!-- END_SUPERVISED_TEST_RESULTS -->

## 6. Problemas y resoluciones

| Problema | Diagnóstico y resolución | Verificación |
|---|---|---|
| PDF oficial disponible después del inicio | Se aplicó la especificación del trabajo al comenzar. Cuando el usuario añadió el PDF a la raíz, se revisaron íntegramente sus cinco páginas y se contrastaron sus requisitos. | La sección 9 permite los valores de entrenamiento ya fijados. La sección 11 confirma los cinco formatos obligatorios. |
| Prefijo E5 aislado distinto del concatenado | Después de dos tokens de «passage:», el espacio aislado produjo un token independiente que se fusiona con el primer token de contenido cuando hay texto. Se toma el prefijo sin ese espacio para contar sus IDs y se codifica el texto prefijado completo. | Corpus completo, longitudes exactas y comparación con tokenización directa de documentos cortos, cobertura y re-encoding. |
| Terminación por memoria del primer intento supervisado | El kernel terminó FT01 al superar la memoria disponible con batch físico 16, antes de guardar checkpoint. Se archivó el protocolo inicial y se fijaron batch físico 4 y acumulación 4 para todas las fases. Se conservaron FP32, 512 tokens, tres épocas y todas las filas oficiales. | Protocolo definitivo congelado y registros locales en `batch16_attempt.log`, `batch16_oom.log` y `experiments_execution.log`. |
| Equivalencia tras reanudar | La primera prueba exigía una huella binaria idéntica y detectó variación numérica. Se comprobó la igualdad del RNG y del programador, junto con tolerancias FP32 en pesos y optimizador. | La prueba de interrupción controlada pasó. El ajuste oficial completó las tres ejecuciones sin reanudación. |
| PyTorch y checkpoints ausentes | Se creó `.venv` con `uv`, se instaló la rueda oficial CPU y se almacenaron los archivos de Hugging Face en la caché de las dos revisiones fijadas. El filtro de archivos se limita a config, tokenizador y safetensors. | Imports verificados, E5 completo y carga de las mismas revisiones con `HF_HUB_OFFLINE=1`. |

## 7. Pruebas

Pasaron 42 pruebas en total, 30 de las etapas anteriores y 12 de Etapa III. La integración ejecutó consultas libres para ambos métodos, consulta individual y navegación por el menú. El smoke de clasificación oficial se realiza sobre dos filas de train antes de inferir test. La suite de clasificación comprobó las predicciones, el manifiesto, las matrices y el modelo final del protocolo. Una prueba aislada con un modelo pequeño interrumpió después de una época y confirmó que la reanudación restaura RNG, programador y optimizador, con pesos equivalentes dentro de tolerancias FP32. Los tres ajustes oficiales se ejecutaron completos. Se recalcularon las tablas y se comprobó que el TSV oficial de test y su recibo conservaron su fecha y tamaño. [Bitácora](results/stage3/final_tests.log)

## 8. Integridad

El estado inicial correspondía al commit `af66fb876a55b896f04a3b32e5b9fb3193376b71` con el árbol limpio. Se registran 57 rutas protegidas en [protected_initial.sha256](results/stage3/protected_initial.sha256) y se contrasta byte a byte con [protected_final.sha256](results/stage3/protected_final.sha256). Incluyen corpus raw y normalizado, consultas, qrels, auditorías, particiones, resultados, experimentos y modelos históricos. También se registró por separado el SHA-256 del PDF suministrado durante la sesión. Se verificaron las 2,000 noticias y 15 consultas. Las particiones originales fueron 1,400 / 300 / 300 con el conteo por categoría solicitado. El ganador de K-Means histórico corresponde a `EXP_B_021`.

## 9. Matriz de cumplimiento

La auditoría final registra los 30 puntos solicitados, las cantidades de filas, la secuencia temporal de la evaluación y la verificación de 57 hashes. [Auditoría final](results/stage3/final_audit.json)

| Requisito del PDF | Implementación | Evidencia | Estado |
|---|---|---|---|
| Corpus, consultas, qrels y particiones exactos | Verificación de hashes, IDs, texto y categorías | Manifiestos y `baseline_audit.json` | Verificado |
| Conservar Etapas I y II | Rutas de salida independientes, CLI histórica | 57 hashes, 30 pruebas | Verificado |
| Un encoder E5 fijo y un vector por noticia | Inferencia, token IDs y agregación L2 | `document_embeddings.npy`, metadatos | Verificado |
| Mismo campo que el baseline | Usar cuerpo únicamente | Configuración y baseline recalculado | Verificado |
| 15 consultas, 150 devoluciones | Coseno, desempate por orden de corpus | `embeddings_rankings.tsv` | Verificado |
| P, R, F1, RR/MRR y nDCG históricos | Llamada directa al evaluador | `retrieval_comparison.tsv` | Verificado |
| Global y por dificultad | Promedios macro, delta por métrica | `retrieval_averages.tsv` | Verificado |
| Casos y cobertura de qrels | Cuatro consultas con evidencia | `retrieval_case_analysis.tsv`, cobertura | Verificado |
| Un Transformer ajustado con título+cuerpo | DistilBERT con cabeza y gradientes | Protocolo y auditoría | Verificado |
| FT01 y FT02, selección solo con dev | Inicios separados y comparación por macro-F1 | TSV de experimentos y selección | Verificado |
| Reajuste con train+dev y test excluido | Reinicialización y control de hashes | Modelo y manifiesto final | Verificado |
| 300 predicciones y métricas oficiales | Persistencia, recibo y exportación | Salidas supervisadas y recibo de test | Verificado |
| Comparación con LR y error cualitativo | Comparación por ID, matrices y notas | TSV de comparación y casos | Verificado |
| Inferencia y demostración integradas | CLI y menú con carga diferida | Pruebas de recuperación y clasificación | Verificado |
| Entorno y reproducibilidad | Revisiones fijadas, dependencias y bitácora | JSON de entorno y README | Verificado |
| Auditoría directa del enunciado | Lectura completa de secciones 1–13 | `01_news_Stage_III.pdf` y `official_specification.sha256` | Verificado |
| Informe académico y equipo | PDF de entrega, nombres y gestión de equipo de 3–4 | Fase académica posterior | Fuera del alcance de esta ejecución |

## 10. Instrucciones de ejecución

Desde la raíz del repositorio, usar los comandos del [README](README.md). Las etapas de ejecución son:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements-stage3.txt
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
python -m stage3.audit
python -m stage3.semantic_retrieval
python -m stage3.evaluate_retrieval
python -m stage3.analyze_cases retrieval
python -m stage3.train_transformer dev --physical-batch 4
python -m stage3.train_transformer refit --physical-batch 4
python -m stage3.evaluate_classifier
python -m stage3.analyze_cases classification
python -m stage3.audit
python -m unittest -v test_project test_stage3
sha256sum -c results/stage3/protected_final.sha256 results/stage3/official_specification.sha256
```

Demostración separada, con los artefactos guardados:

```bash
export HF_HUB_OFFLINE=1
python main.py --semantic --query "international trade disputes"
python main.py --lexical --query "international trade disputes"
python main.py --retrieval-comparison --query-id Q15
python main.py --retrieval-comparison
python main.py --transformer --text "Microsoft announced a new AI platform"
python main.py --transformer-results
```

## 11. Resultados finales

| Comparación global | Baseline histórico | Etapa III | Delta |
|---|---:|---:|---:|
| P@10 | .320000 | .440000 | +.120000 |
| R@10 | .172667 | .217333 | +.044667 |
| F1@10 | .219566 | .285347 | +.065781 |
| MRR | .576296 | .761376 | +.185079 |
| nDCG@10 | .334886 | .470660 | +.135774 |

La comparación supervisada de la sección 5 incluye métricas dev y test, delta frente a LogisticRegression, F1 por clase y matrices. [TSV final](results/stage3/classification_comparison.tsv)

## 12. Entregas académicas y límites

El notebook ilustrativo y el informe académico PDF quedan para la fase siguiente. Ese informe debe identificar al equipo original, como pide el enunciado. Los juicios adicionales de recuperación quedarían fuera del benchmark congelado. El truncamiento de parte de la entrada supervisada y un único ajuste por configuración limitan la interpretación. Las predicciones históricas de test eran conocidas con anterioridad. El registro de la selección excluye dichas métricas y documenta la decisión anterior a la inferencia de DistilBERT sobre test.
