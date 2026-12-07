# Ampliación de juicios de recuperación

La versión anterior (303 positivos) se conserva junto con su registro de congelación y SHA256SUMS en este directorio. La ampliación fue autorizada para los rankings almacenados de Etapas I y III y utiliza la escala y las cinco necesidades históricas. Las 39 valoraciones fueron realizadas analíticamente por el agente; no son aprobación humana. La revisión produjo 38 grados 0 y un grado 1; este último se propagó a las tres consultas equivalentes, alcanzando 306 positivos.

`changed_manifest.json` enlaza hashes históricos y actuales de los archivos modificados que figuraban en el manifiesto de integridad de Etapa III. El manifiesto original permanece intacto. `judgments_agent.tsv` conserva las primeras anotaciones individuales; los juicios oficiales y la constancia de segunda revisión figuran en `data/pool_human_review.tsv` y `data/qrels_validation_evidence.tsv`. La ampliación no cubre todas las combinaciones del corpus.

`results/stage3/final_audit.json`, `baseline_audit.json`, `protected_initial.sha256` y `protected_final.sha256` documentan el cierre histórico anterior; no representan la auditoría de esta ampliación. Los controles actuales usan `changed_manifest.json` y `work_relevance_update/audit.py`.
