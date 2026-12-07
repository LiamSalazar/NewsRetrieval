"""Persist test inference once, then derive comparisons from the saved predictions."""
from __future__ import annotations

import fcntl
from collections import Counter

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from train_classifier import aggregate_metrics

from .audit import BASELINE, baseline_predictions, verify_frozen
from .common import (DISTILBERT, LABEL2ID, LABELS, OUT, PARTITIONS, load_corpus, load_partitions,
                     read_json, read_tsv, sha256, torch_runtime, validate_predictions, write_json, write_tsv)
from .train_transformer import MODEL, choose, freeze, predict, prediction_rows, prepare

METRIC_KEYS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def final_checkpoint(directory=OUT / "transformer_best"):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    manifest = read_json(directory / "training.json")
    hashes = manifest["artifact_sha256"]
    if (hashes.get("model.safetensors") != manifest["weights_sha256"]
            or any(sha256(directory / name) != expected for name, expected in hashes.items())):
        raise ValueError("El checkpoint o el tokenizador definitivo no coincide con el manifiesto.")
    if manifest["protocol"]["checkpoint_revision"] != DISTILBERT[1]:
        raise ValueError("La revisión del modelo definitivo es incompatible.")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, use_safetensors=True)
    if model.config.label2id != LABEL2ID or model.config.id2label != dict(enumerate(LABELS)):
        raise ValueError("El checkpoint tiene un mapeo de categorías incompatible.")
    return tokenizer, model.eval(), manifest


def final_predictions(partitions, selection):
    from transformers import DataCollatorWithPadding

    checkpoint = OUT / "transformer_best"
    manifest_path = checkpoint / "training.json"
    manifest = read_json(manifest_path)
    if (selection["experiment_id"] != manifest["selected"]
            or selection["protocol_sha256"] != sha256(OUT / "fine_tuning_protocol.json")
            or manifest["protocol"]["partition_sha256"] != sha256(PARTITIONS)
            or manifest["stats"]["training_documents"] != 1700
            or sha256(checkpoint / "model.safetensors") != manifest["weights_sha256"]):
        raise ValueError("El checkpoint definitivo no corresponde al reajuste congelado.")
    intent = {"selection_sha256": sha256(OUT / "selection.json"),
              "final_training_sha256": sha256(manifest_path),
              "partition_sha256": sha256(PARTITIONS), "test_documents": len(partitions["test"])}
    path = OUT / "classification_predictions.tsv"
    receipt = OUT / "official_test_receipt.json"
    intent_path = OUT / "official_test_protocol.json"
    with (OUT / "official_test.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and not intent_path.exists():
            raise ValueError("Las predicciones existentes carecen de un protocolo de test previo.")
        freeze(intent_path, intent)
        if path.exists():
            rows = read_tsv(path)
        elif receipt.exists():
            raise FileNotFoundError("Las predicciones oficiales ya fueron emitidas. Recupera el TSV original.")
        else:
            tokenizer, model, _ = final_checkpoint()
            config = manifest["protocol"]
            _, device = torch_runtime(config["torch_threads"])
            model.to(device)
            collator = DataCollatorWithPadding(tokenizer)
            smoke, _ = prepare(partitions["train"][:2], tokenizer)
            predict(model, smoke, collator, device, 2)
            test, _ = prepare(partitions["test"], tokenizer)
            scores = predict(model, test, collator, device, config["physical_batch_size"])
            rows = prediction_rows(partitions["test"], scores, "test", selection["experiment_id"])
            validate_predictions(rows, partitions["test"])
            write_tsv(path, rows)
        validate_predictions(rows, partitions["test"])
        if any(r["split"] != "test" or r["model"] != MODEL or
               r["experiment_id"] != selection["experiment_id"] for r in rows):
            raise ValueError("Las predicciones de test no corresponden al reajuste seleccionado.")
        freeze(receipt, {**intent, "predictions_sha256": sha256(path)})
    return rows


def class_metrics(rows, exp, model, split):
    gold = [r["gold_label"] for r in rows]
    predicted = [r["predicted_label"] for r in rows]
    base = {"experiment_id": exp, "model": model, "split": split}
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=LABELS, zero_division=0)
    per_class = [{**base, "category": label, "precision": p, "recall": r, "f1": f, "support": int(s)}
                 for label, p, r, f, s in zip(LABELS, precision, recall, f1, support)]
    matrix = confusion_matrix(gold, predicted, labels=LABELS)
    confusion = [{**base, "gold_label": label, **dict(zip(LABELS, map(int, counts)))}
                 for label, counts in zip(LABELS, matrix)]
    return aggregate_metrics(exp, model, split, gold, predicted), per_class, confusion


def compare_documents(baseline, transformer):
    reference = {row["document_id"]: row for row in baseline}
    compared = []
    for row in transformer:
        doc_id = row["document_id"]
        gold, actual = row["gold_label"], row["predicted_label"]
        old = reference[doc_id]["predicted_label"]
        if reference[doc_id]["gold_label"] != gold:
            raise ValueError(f"Etiquetas distintas para {doc_id}.")
        before, after = gold == old, gold == actual
        state = {(True, True): "both_correct", (False, True): "transformer_improved",
                 (True, False): "transformer_worse", (False, False): "both_wrong"}[before, after]
        compared.append({"document_id": doc_id, "gold_label": gold, "logistic_regression": old,
                         "transformer": actual, "baseline_correct": before, "transformer_correct": after,
                         "status": state})
    return compared


def run():
    verify_frozen()
    partitions = load_partitions()
    selection = read_json(OUT / "selection.json")
    winner = selection["experiment_id"]
    experiments_path = OUT / "fine_tuning_experiments.tsv"
    if (selection["experiments_sha256"] != sha256(experiments_path)
            or winner != choose(read_tsv(experiments_path))):
        raise ValueError("La selección congelada es inconsistente con los resultados de dev.")
    dev_path = OUT / f"{winner}_dev_predictions.tsv"
    if read_json(OUT / f"{winner}_result.json")["dev_predictions_sha256"] != sha256(dev_path):
        raise ValueError("Las predicciones de desarrollo cambiaron.")
    dev = read_tsv(dev_path)
    validate_predictions(dev, partitions["dev"])
    test = final_predictions(partitions, selection)
    metrics, comparison, per_class, confusion = [], [], [], []
    for split, predictions in (("dev", dev), ("test", test)):
        baseline = baseline_predictions(split, partitions[split])
        old, detail, matrix = class_metrics(baseline, BASELINE, "LogisticRegression", split)
        per_class.extend(detail)
        confusion.extend(matrix)
        new, detail, matrix = class_metrics(predictions, winner, MODEL, split)
        per_class.extend(detail)
        confusion.extend(matrix)
        metrics.append(new)
        comparison.extend((old, new, {"experiment_id": f"{winner}-{BASELINE}",
                          "model": "delta_distilbert_minus_logistic", "split": split,
                          **{key: new[key] - old[key] for key in METRIC_KEYS}}))
        if split == "test":
            compared = compare_documents(baseline, predictions)
            write_tsv(OUT / "classification_document_comparison.tsv", compared)
            counts = Counter(row["status"] for row in compared)
            write_json(OUT / "classification_case_counts.json", {
                key: counts[key] for key in ("both_correct", "transformer_improved", "transformer_worse", "both_wrong")})
            raw = load_corpus()
            audit = {r["document_id"]: r for r in read_tsv(OUT / "tokenization_audit.tsv")}
            evidence = [{**r, "title": raw[r["document_id"]]["title"],
                         "excerpt": raw[r["document_id"]]["description/body"][:450],
                         "discarded_tokens": audit[r["document_id"]]["discarded_tokens"]}
                        for r in compared if r["status"] != "both_correct"]
            write_tsv(OUT / "classification_case_evidence.tsv", evidence, [
                *compared[0].keys(), "title", "excerpt", "discarded_tokens"])
    write_tsv(OUT / "classification_metrics.tsv", metrics)
    write_tsv(OUT / "classification_comparison.tsv", comparison)
    write_tsv(OUT / "classification_per_class_metrics.tsv", per_class)
    write_tsv(OUT / "classification_confusion_matrices.tsv", confusion)


if __name__ == "__main__":
    run()
