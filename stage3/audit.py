"""Verify frozen files and recompute both historical baselines."""
from __future__ import annotations

import math
import shutil
import statistics
import subprocess
from collections import defaultdict

from evaluation import MAIN_CONFIGURATION, METRICS, calculate_metrics, load_benchmark, validate_benchmark
from train_classifier import aggregate_metrics

from .common import (OUT, ROOT, environment, load_corpus, load_partitions, read_json, read_tsv,
                     sha256, validate_predictions, write_json)

LEXICAL = "stage1_body_1_tfidf"
BASELINE = "EXP_A_046"


def benchmark(documents):
    queries, qrels = load_benchmark(ROOT / "data/queries.tsv", ROOT / "data/qrels.tsv")
    summary = validate_benchmark(queries, qrels, documents.values())
    if MAIN_CONFIGURATION != "body_1_tfidf":
        raise ValueError("El baseline léxico no corresponde al campo body.")
    return queries, qrels, summary


def rankings(rows, queries, documents):
    groups = defaultdict(list)
    for row in rows:
        groups[row["query_id"]].append(row)
    if set(groups) != {query["query_id"] for query in queries}:
        raise ValueError("El ranking no cubre las mismas 15 consultas.")
    for query_id, group in groups.items():
        group.sort(key=lambda row: int(row["rank"]))
        ids = {row["document_id"] for row in group}
        scores = [float(row["score"]) for row in group]
        if (len(ids) != 10 or not ids <= documents.keys()
                or [int(row["rank"]) for row in group] != list(range(1, 11))
                or not all(math.isfinite(score) for score in scores)
                or scores != sorted(scores, reverse=True)):
            raise ValueError(f"Ranking inválido para {query_id}")
    return groups


def baseline_predictions(split, partition):
    rows = [row for row in read_tsv(ROOT / "classification_predictions.tsv")
            if row["split"] == split and row["model"] == "LogisticRegression"
            and row["experiment_id"] == (BASELINE if split == "dev" else "test")]
    validate_predictions(rows, partition)
    return rows


def verify_frozen(write_final=False):
    path = OUT / "protected_initial.sha256"
    manifest = path.read_text(encoding="utf-8")
    changes = {row["file"]: row for row in read_json(ROOT / "data/relevance_update_2026/changed_manifest.json")}
    hashes = {}
    for line in manifest.splitlines():
        expected, filename = line.split("  ", 1)
        current = sha256(ROOT / filename)
        change = changes.get(filename)
        if change and (change["historical_sha256"] != expected or change["updated_sha256"] != current):
            raise ValueError(f"La revisión autorizada no coincide: {filename}")
        if expected != current and not change:
            raise ValueError(f"El archivo congelado cambió: {filename}")
        hashes[filename] = current
    if write_final:
        (OUT / "protected_final.sha256").write_text(
            "".join(f"{digest}  {filename}\n" for filename, digest in hashes.items()), encoding="utf-8")
    return len(hashes)


def run():
    count = verify_frozen(write_final=True)
    documents, partitions = load_corpus(), load_partitions()
    queries, qrels, summary = benchmark(documents)
    groups = rankings(read_tsv(ROOT / "results/rankings.tsv"), queries, documents)
    historical = {row["query_id"]: row for row in read_tsv(ROOT / "results/metrics.tsv")
                  if row["configuration"] == MAIN_CONFIGURATION}
    metrics = {}
    for qid, group in groups.items():
        metrics[qid] = calculate_metrics([row["document_id"] for row in group], qrels[qid])
        for key, value in metrics[qid].items():
            if not math.isclose(value, float(historical[qid][key]), abs_tol=1e-8):
                raise ValueError(f"Métrica léxica histórica distinta en {qid} {key}")
    lexical = {key: sum(row[key] for row in metrics.values()) / len(metrics) for key in METRICS}
    configurations = [r for r in read_tsv(ROOT / "results/comparison.tsv") if r["difficulty_level"] == "all"]
    by_ndcg = max(configurations, key=lambda row: float(row["ndcg@10"]))
    if len(configurations) != 12 or by_ndcg["configuration"] != MAIN_CONFIGURATION:
        raise ValueError("El baseline no es la mejor de las 12 configuraciones históricas por nDCG@10.")
    for key, value in lexical.items():
        if not math.isclose(value, float(by_ndcg[key]), abs_tol=1e-8):
            raise ValueError(f"Métrica global del baseline incompatible en {key}")
    historical_supervised = {row["split"]: row for row in read_tsv(ROOT / "classification_metrics.tsv")
                             if row["model"] == "LogisticRegression"}
    supervised = {}
    for split in ("dev", "test"):
        rows = baseline_predictions(split, partitions[split])
        computed = aggregate_metrics(BASELINE, "LogisticRegression", split,
                                     [r["gold_label"] for r in rows], [r["predicted_label"] for r in rows])
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            if not math.isclose(computed[key], float(historical_supervised[split][key]), abs_tol=1e-12):
                raise ValueError(f"Métrica histórica distinta en {split} {key}")
        supervised[split] = computed
    classifier = read_json(ROOT / "results/classifier_best_metadata.json")
    clustering = read_json(ROOT / "results/kmeans_best_metadata.json")
    experiments = read_tsv(ROOT / "experiments.tsv")
    classifiers = [r for r in experiments if r["task"] == "classification"]
    best_classifier = max(classifiers, key=lambda r: float(r["dev_metric"]))
    if (classifier["experiment_id"] != BASELINE or clustering["experiment_id"] != "EXP_B_021"
            or best_classifier["experiment_id"] != BASELINE or len(classifiers) != 72 or len(experiments) != 101):
        raise ValueError("Los ganadores o la cantidad de experimentos de Etapa II difieren.")
    write_json(OUT / "baseline_audit.json", {"files_verified": count, "documents": len(documents),
               "partitions": {k: len(v) for k, v in partitions.items()}, "benchmark": summary,
               "lexical": lexical, "lexical_baseline_by_global_ndcg": by_ndcg["configuration"],
               "lexical_configurations": len(configurations), "supervised": supervised,
               "classifier": classifier, "clustering": clustering})


def record_environment():
    info = environment()
    fields = {"embedding_generation_seconds": ("embedding_metadata.json", "generation_seconds"),
              "FT01_seconds": ("FT01_result.json", "training_seconds"),
              "FT02_seconds": ("FT02_result.json", "training_seconds"),
              "refit_seconds": ("final_training.json", "training_seconds")}
    for field, (filename, key) in fields.items():
        path = OUT / filename
        info[field] = read_json(path)[key] if path.exists() else None
    if shutil.which("lspci"):
        pci = subprocess.run(["lspci"], capture_output=True, text=True, check=False)
        info["graphics_adapters"] = [line for line in pci.stdout.splitlines()
                                     if "VGA compatible controller" in line or "3D controller" in line]
    write_json(OUT / "environment_info.json", info)


def record_tokenization_summary():
    path = OUT / "tokenization_audit.tsv"
    if not path.exists():
        return
    by_split = defaultdict(list)
    for row in read_tsv(path):
        by_split[row["split"]].append(int(row["original_tokens"]))
    summary = {}
    for split, lengths in by_split.items():
        counts = [sum(low <= n < high for n in lengths)
                  for low, high in ((0, 129), (129, 257), (257, 385), (385, 513), (513, math.inf))]
        summary[split] = {"documents": len(lengths), "mean": statistics.mean(lengths),
                          "median": statistics.median(lengths), "max": max(lengths),
                          "truncated_documents": counts[-1],
                          "truncation_percent": 100 * counts[-1] / len(lengths),
                          "discarded_tokens": sum(max(n - 512, 0) for n in lengths),
                          "distribution": dict(zip(("0-128", "129-256", "257-384", "385-512", "513+"), counts))}
    write_json(OUT / "tokenization_summary.json", summary)


if __name__ == "__main__":
    run()
    record_environment()
    record_tokenization_summary()
