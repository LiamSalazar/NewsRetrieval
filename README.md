# NewsRetrieval

Proyecto universitario de PLN tradicional sobre 2,000 noticias en inglés. Etapa I recupera noticias con VSM y similitud coseno; Etapa II clasifica sus categorías y compara agrupamientos con K-Means. El informe académico final en PDF está pendiente deliberadamente.

## Instalación

Entorno validado: Python 3.12.3 en Linux, scikit-learn 1.6.1, spaCy 3.8.5 y modelo inglés 3.8.0. Las dependencias están en `requirements.txt`; las versiones ejecutadas, en `results/environment_info.json`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

En Windows, activar con `.venv\Scripts\activate`. Ejecutar los comandos desde la raíz del repositorio.

## Estructura y entregables

- `collector.py`, `retrieval.py`, `evaluation.py`: adquisición protegida, normalización, doce espacios VSM y evaluación de Etapa I.
- `main.py`: consultas e inspección de ambas etapas.
- `split_data.py`, `pipelines.py`, `experiment_utils.py`, `train_classifier.py`, `train_unsupervised.py`: procesos de Etapa II y registro experimental.
- `data/`: corpus original/normalizado, consultas, qrels y evidencia de la referencia congelada.
- `results/`: vectores de recuperación, rankings, métricas, figuras, modelos finales, metadatos y entorno.
- `labeled_documents.tsv`, `split_summary.tsv`, `label_distribution.tsv`, `split_audit.tsv`: texto, etiquetas y evidencia de particiones.
- `classification_*.tsv`: predicciones, métricas agregadas/por clase, confusión y diez errores dev analizados.
- `clustering_results.tsv`, `clustering_metrics.tsv`, `cluster_summary.tsv`: asignaciones, evaluación del seleccionado, tamaños, diez términos y dos ejemplos por cluster.
- `clustering_dev_experiments.tsv`: comparación de los 29 ensayos con tamaños y espacio geométrico; complementa `experiments.tsv`, no lo duplica.
- `clustering_stability.tsv`, `clustering_contingency.tsv`: estabilidad entre semillas y evaluación externa.
- `clustering_dev_interpretation.tsv`: términos y representantes de dev con el ajuste de selección en train.
- `experiments.tsv`: 101 experimentos (72 clasificación, 29 K-Means), parámetros y decisiones.
- `test_project.py`: pruebas con unittest.
- `PhasesInstructions/`: enunciado disponible de Etapa I. El PDF oficial de Etapa II no está disponible; el cumplimiento se contrasta con la especificación proporcionada, no directamente con ese PDF.

## Ejecución e inspección

Los artefactos necesarios ya están incluidos. Para consultarlos sin entrenar ni descargar:

```bash
python main.py --query "government surveillance and privacy" --field body --ngram 1 --representation tfidf
python main.py --supervised
python main.py --unsupervised
python -m unittest -v test_project
```

Para reproducir Etapa II (entrena los experimentos y actualiza sus entregables):

```bash
python split_data.py
python train_classifier.py
python train_unsupervised.py
```

Para Etapa I: `python main.py --collect` valida el corpus existente; `--prepare` regenera representaciones; `--benchmark` valida la referencia y `--benchmark --frozen` recalcula las doce configuraciones y sobrescribe sus salidas. No es necesario regenerar el benchmark para usar los artefactos entregados. El menú `python main.py` también permite consultar los resultados.

## Notebooks ilustrativos

Abrir desde la raíz con un entorno Jupyter que utilice las dependencias anteriores:

- `NewsRetrieval_Pipeline.ipynb`: notebook original de Etapa I, conservado. Su celda de evaluación recalcula y escribe resultados; no ejecutarla si se desea mantener los exports históricos byte a byte.
- `NewsRetrieval_Etapa_II.ipynb`: corpus, normalización, representaciones, clasificación, diez errores, K-Means, interpretación, estabilidad/contingencia y resultados finales. Completamente ejecutado; lee artefactos y realiza una inferencia puntual, sin descargas, reentrenamientos completos ni escritura de resultados. Matplotlib se usa solo para tamaños de clusters.

Ejecución programática del notebook nuevo, sin instalar otra interfaz:

```python
import nbformat
from nbclient import NotebookClient
n = nbformat.read('NewsRetrieval_Etapa_II.ipynb', as_version=4)
NotebookClient(n, timeout=120, kernel_name='python3', resources={'metadata': {'path': '.'}}).execute()
nbformat.write(n, 'NewsRetrieval_Etapa_II.ipynb')
```

## Protocolo y resultados

Texto = título + cuerpo; categorías originales `deportes`, `finanzas`, `tecnologia`. Dos divisiones estratificadas con shuffle=True y random_state=0 conservan 1400/300/300 documentos; dev/test tienen 100 por categoría. No se ajustan vectorizadores ni SVD con dev/test durante la selección.

Tres normalizaciones: minúsculas/espacios; limpieza y stopwords; limpieza, stopwords y lematización. Representaciones: binaria (1,1), frecuencia (1,2), TF-IDF (1,1) y (1,2), con min_df=2. La comparación binaria/frecuencia cambia también n-gramas, por lo que no aísla solo la ponderación.

MultinomialNB, LogisticRegression y LinearSVC se seleccionan por macro-F1 dev. Solo el ganador se reajusta con train+dev para test. EXP_A_046 (LogisticRegression C=5, stopwords, TF-IDF 1–2) obtiene macro-F1 dev 0.89655 y test 0.89374. Las predicciones contienen los tres mejores modelos dev y solo el ganador test (`experiment_id=test`). Las diez notas son análisis asistidos sobre dev, preservados por ID y etiquetas real/predicha.

K-Means conserva EXP_B_001–017 y añade 018–029: TF-IDF lematizado, SVD 50/100, con/sin L2 posterior, k=3/4/5. Comparar con 012/013/014 aísla SVD para el mismo k; pares con igual k/dimensión aíslan L2. La selección se revisó entre EXP_B_002 y EXP_B_021 exclusivamente en dev. No se comparan directamente silhouettes de conteos sin normalizar y TF-IDF reducido con L2: miden geometrías diferentes. El producto anterior por entropía no resuelve esta incompatibilidad y puede seguir premiando grupos dominados por longitud. Se revisaron separación positiva, estabilidad entre cinco semillas, tamaños y términos/documentos representativos, sin categorías ni test. Esta selección entre dos finalistas es un juicio cualitativo documentado, no una optimización automática de los 29 ensayos.

Se eligió EXP_B_021 (TF-IDF 1–2, lematización, SVD 50, L2, k=3): silhouette dev 0.07648 y tamaños 95/103/102. El análisis dev identifica vocabulario de deportes; economía y política; y tecnología y ciencia, con mezclas. El baseline EXP_B_002 tenía silhouette 0.28094 pero tamaños 79/1/215/5 y términos genéricos. Las cinco semillas para 021 producen ARI entre particiones de 0.9205 a 1.0000. Estabilidad no implica calidad temática; ni la inspección manual ni la silhouette prueban que los temas sean puros. Los resultados test históricos ya eran conocidos, pero no se usaron para decidir.

Los términos de clusters son promedios de pesos del vectorizador original entre miembros train+dev; los ejemplos son los más cercanos al centroide en el espacio de ajuste. Contingencia dev procede del ajuste train y test del ajuste train+dev; los IDs de cluster entre ajustes no se equiparan. ARI/NMI respecto a categorías son exclusivamente evaluación externa, distintos del ARI entre semillas.

## Integridad y limitaciones

El corpus raw permanece congelado; la referencia histórica se conserva y el benchmark fue ampliado posteriormente. Su SHA-256 histórico se reproduce serializando raw con CRLF; el archivo entregado usa LF. Normalizado y vectores fueron recuperados del commit `b02a7f9a`, con hashes exactos de `results/report_data.json`; no se reemplazaron hashes históricos. Las métricas históricas de las 180 evaluaciones fueron comprobadas; body_1_tfidf obtuvo entonces P@10 0.3200, R@10 0.1727, F1@10 0.2196, MRR 0.5763, nDCG@10 0.3349.

La referencia actual incluye 306 juicios positivos (303 históricos más tres propagados): nueve consultas exceden el intervalo literal de 10–15 de Etapa I. La validación histórica es analítica delegada, no aprobación humana institucional. Los resultados con similitud cero se ordenan por posición original y se evalúan sin alterar el protocolo.

Test ya fue observado históricamente; no puede llamarse inédito. No se usa para seleccionar. Configuraciones secundarias pueden variar entre entornos (hasta 0.00672 en macro-F1 dev y 0.00199 en silhouette histórica); las configuraciones históricas conservan sus resultados. SciPy puede emitir la advertencia `Unknown solver options: iprint` durante entrenamiento con sklearn 1.6.1. El notebook nuevo utiliza resultados guardados y no ejecuta esos ajustes.

## Etapa III

La recuperación semántica usa [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) por su entrenamiento contrastivo, sus prefijos de recuperación y sus 384 dimensiones. Usa el cuerpo original de las 2,000 noticias, el mismo campo que `body_1_tfidf`. Promedia los vectores normalizados de ventanas de 448 tokens con solapamiento de 64 y normaliza el vector final. La búsqueda por coseno usa NumPy.

La clasificación usa [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased), un encoder compacto preentrenado en inglés con una cabeza de tres clases. Se actualizan todos los pesos. La única diferencia entre FT01 y FT02 es el learning rate. Se elige por macro-F1 en dev y se reinicializa el ganador para entrenarlo con train+dev. La entrada es título más cuerpo, con padding dinámico y truncamiento a la derecha a 512 tokens.

Los módulos nuevos están en `stage3/` y las salidas en `results/stage3/`. Las revisiones, versiones, duraciones y limitaciones se registran en el [informe técnico](STAGE_III_IMPLEMENTATION_REPORT.md). El protocolo se contrastó con las cinco páginas del [enunciado oficial](01_news_Stage_III.pdf). Su tabla de hiperparámetros presenta valores iniciales. Las dos configuraciones usan tres épocas y difieren solo en el learning rate.

### Instalación en Linux

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements-stage3.txt
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
```

El archivo incluye PyTorch CPU. En esta ejecución se usó Python 3.12.3, PyTorch 2.7.1+cpu y Transformers 4.53.3. Los comandos históricos siguen usando `requirements.txt`. La primera ejecución descarga las revisiones fijadas de Hugging Face si faltan en la caché.

### Reproducción experimental

```bash
python -m stage3.audit
python -m stage3.semantic_retrieval
python -m stage3.evaluate_retrieval
python -m stage3.analyze_cases retrieval
python -m stage3.train_transformer dev --physical-batch 4
python -m stage3.train_transformer refit --physical-batch 4
python -m stage3.evaluate_classifier
python -m stage3.analyze_cases classification
python -m stage3.audit
```

FT01, FT02 y el reajuste usan semilla 0, tres épocas, cuatro hilos, FP32 y batch efectivo 16 mediante acumulación. Reserva al menos 2 GiB libres tras instalar el entorno y descargar los checkpoints para escrituras atómicas, estado de optimizador y modelo final. Si el entrenamiento se interrumpe, vuelve a ejecutar la misma fase con las mismas opciones. Los checkpoints intermedios se guardan cada 22 actualizaciones y al final de cada época, y se retiran tras persistir el resultado correspondiente.

`evaluate_classifier` usa un manifiesto de selección y un recibo con hashes para reaprovechar el TSV oficial de test en ejecuciones posteriores. `evaluate_retrieval --reuse-rankings` recalcula tablas desde los rankings guardados. Las notas de casos supervisados se revisan frente a la salida oficial antes de ejecutar `analyze_cases classification`.

### Demostración con artefactos guardados

```bash
export HF_HUB_OFFLINE=1
python main.py --lexical --query "international trade disputes"
python main.py --semantic --query "international trade disputes"
python main.py --retrieval-comparison
python main.py --retrieval-comparison --query-id Q15
python main.py --transformer --text "Microsoft announced a new AI platform"
python main.py --transformer --document-id "$(sed -n '2s/\t.*//p' labeled_documents.tsv)"
python main.py --transformer-results
python main.py
```

Opción 7 abre el menú de Etapa III. La demostración semántica carga el índice guardado y el checkpoint E5 de la caché. La supervisada carga `results/stage3/transformer_best/`. Los pesos ajustados y el estado del optimizador se guardan localmente. Consultar tablas no ejecuta inferencia de test.

### Resultados y pruebas

Con la referencia ampliada, E5 obtuvo P@10 0.4467, R@10 0.2183, F1@10 0.2873, MRR 0.7614 y nDCG@10 0.4722. El baseline léxico obtuvo 0.3200, 0.1717, 0.2185, 0.5763 y 0.3349, respectivamente. Los 48 pares antes sin juicio fueron evaluados analíticamente por el agente; no representan aprobación humana.

FT01 obtuvo macro-F1 de 0.9128 en dev y FT02 obtuvo 0.9160. FT02 se reajustó con 1,700 noticias y logró 0.9267 de accuracy y 0.9267 de macro-F1 en las 300 de test. LogisticRegression obtuvo 0.8933 y 0.8937. Se corrigieron 14 errores de LogisticRegression y aparecieron cuatro errores nuevos.

Los rankings y resultados se consultan en `embeddings_rankings.tsv`, `retrieval_comparison.tsv` y `retrieval_averages.tsv`. La selección supervisada se registra en `fine_tuning_experiments.tsv` y `selection.json`. Las 300 predicciones y métricas finales se guardan en `classification_predictions.tsv` y `classification_metrics.tsv`. El directorio también contiene auditorías de tokens, casos cualitativos, métricas por clase, matrices de confusión y manifiestos de integridad.

```bash
python -m unittest -v test_project test_stage3
sha256sum -c results/stage3/protected_final.sha256
```

Las pruebas de artefactos supervisados requieren haber terminado el reajuste y la evaluación oficial. La evaluación histórica de test ya era conocida y se excluyó del ajuste y la selección de DistilBERT.
