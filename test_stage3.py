"""Stage III contract tests, including persisted official experiment evidence."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from stage3.audit import LEXICAL, benchmark, rankings, verify_frozen
from stage3.common import (BODY, LABEL2ID, LABELS, OUT, ROOT, load_corpus, load_partitions, read_json, read_tsv,
                           sha256, validate_predictions)
from stage3.evaluate_classifier import METRIC_KEYS, class_metrics
from stage3.evaluate_retrieval import PER_QUERY, SEMANTIC, tables
from stage3.semantic_retrieval import CHUNK, MAX_TOKENS, OVERLAP, E5Encoder, SemanticIndex, chunks
from stage3.train_transformer import BATCH, EPOCHS, RATES, batches_by_length, choose, load_tokenizer, prepare


def cli(*args, input_text=None):
    return subprocess.run([sys.executable, "main.py", *args], cwd=ROOT, input=input_text,
                          capture_output=True, text=True, timeout=120)


class IntegrityTests(unittest.TestCase):
    def test_frozen_inputs_and_baselines(self):
        self.assertGreater(verify_frozen(), 40)
        self.assertEqual(sha256(OUT / "protected_initial.sha256"), sha256(OUT / "protected_final.sha256"))
        docs = load_corpus()
        splits = load_partitions()
        self.assertEqual([len(s) for s in splits.values()], [1400, 300, 300])
        queries, qrels, _ = benchmark(docs)
        self.assertEqual(len(queries), 15)
        self.assertEqual(sum(map(len, qrels.values())), 306)
        self.assertEqual(Counter(q["difficulty_level"] for q in queries), {"1": 5, "2": 5, "3": 5})
        audit = read_json(OUT / "baseline_audit.json")
        self.assertAlmostEqual(audit["lexical"]["ndcg@10"], 0.334886059588326)
        self.assertAlmostEqual(audit["supervised"]["test"]["macro_f1"], 0.893737851196264)

    def test_chunk_coverage_and_exact_overlap(self):
        for size in (0, 1, 448, 449, 832, 833, 2700):
            with self.subTest(size=size):
                tokens = list(range(size))
                spans = list(chunks(tokens))
                self.assertEqual(set(tokens), {v for _, _, piece in spans for v in piece})
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], size)
                self.assertTrue(all(len(piece) <= CHUNK and piece == tokens[a:b] for a, b, piece in spans))
                self.assertTrue(all(b - c == OVERLAP for (_, b, _), (c, _, _) in zip(spans, spans[1:])))

    def test_supervised_tokenization_and_order(self):
        self.assertEqual(LABEL2ID, {"deportes": 0, "finanzas": 1, "tecnologia": 2})
        tok = load_tokenizer(local_only=True)
        data, audit = prepare(load_partitions()["train"], tok)
        self.assertEqual(len(data), 1400)
        self.assertTrue(any(r["truncated"] for r in audit))
        self.assertTrue(all(set(row) == {"input_ids", "labels"} for row in data))
        self.assertTrue(all(row["input_ids"][0] == tok.cls_token_id and row["input_ids"][-1] == tok.sep_token_id
                            and len(row["input_ids"]) <= MAX_TOKENS for row in data))
        for epoch in range(EPOCHS):
            batches = batches_by_length(data, epoch)
            self.assertEqual(batches, batches_by_length(data, epoch))
            self.assertEqual(sorted(i for batch in batches for i in batch), list(range(1400)))
            self.assertTrue(all(len(batch) <= BATCH for batch in batches))

    def test_selection_only_depends_on_dev(self):
        data = [{"experiment_id": "FT01", "dev_macro_f1": .8, "test_macro_f1": .95},
                {"experiment_id": "FT02", "dev_macro_f1": .81, "test_macro_f1": .7}]
        self.assertEqual(choose(data), "FT02")
        data[1]["dev_macro_f1"] = .8
        self.assertEqual(choose(data[::-1]), "FT01")

    def test_missing_and_incompatible_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with self.assertRaises(FileNotFoundError):
                SemanticIndex(directory)
            (directory / "embedding_metadata.json").write_text(json.dumps({"field": "title"}))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                SemanticIndex(directory)
        result = cli("--transformer", "--document-id", "invalid-id")
        self.assertEqual(result.returncode, 1)
        self.assertIn("ID de noticia inexistente", result.stdout)
        result = cli("--semantic", "--query", "  ")
        self.assertEqual(result.returncode, 1)
        self.assertIn("consulta no vacía", result.stdout)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = SemanticIndex()

    def test_index_reload_and_real_encoder_reproducibility(self):
        matrix, ids = self.index.matrix, self.index.ids
        self.assertEqual(matrix.shape, (2000, 384))
        self.assertEqual(ids, list(load_corpus()))
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-6)
        fresh = SemanticIndex()
        np.testing.assert_array_equal(matrix, fresh.matrix)
        encoder = E5Encoder()
        self.assertFalse(encoder.model.training)
        self.assertFalse(any(p.requires_grad for p in encoder.model.parameters()))
        audit = read_tsv(OUT / "embedding_chunk_audit.tsv")
        self.assertEqual([r["document_id"] for r in audit], ids)
        self.assertEqual(sum(int(r["chunk_count"]) for r in audit), read_json(OUT / "embedding_metadata.json")["chunks"])
        for row in (min(audit, key=lambda r: int(r["content_tokens"])),
                    max(audit, key=lambda r: int(r["content_tokens"]))):
            doc_id = row["document_id"]
            text = self.index.documents[doc_id][BODY]
            content = encoder.content("passage", text)
            encoded = [encoder.input_ids("passage", piece) for _, _, piece in chunks(content)]
            self.assertEqual(int(row["chunk_count"]), len(encoded))
            self.assertTrue(all(len(ids) <= MAX_TOKENS for ids in encoded))
            expected = encoder.tokenizer("passage: " + text.strip(), truncation=False, verbose=False)["input_ids"]
            if len(encoded) == 1:
                self.assertEqual(encoded[0], expected)
            embedded = encoder.encode(encoded).mean(axis=0)
            np.testing.assert_allclose(embedded / np.linalg.norm(embedded), matrix[ids.index(doc_id)], atol=2e-6)
        query = "cross-border tariff disputes between trading partners"
        vector = encoder.query(query)
        scores = self.index.matrix @ vector
        cos = scores / (np.linalg.norm(self.index.matrix, axis=1) * np.linalg.norm(vector))
        np.testing.assert_allclose(scores, cos, atol=3e-7)
        with patch.object(self.index, "encoder", encoder):
            first, second = self.index.search(query), self.index.search(query)
        self.assertEqual(first, second)
        self.assertEqual(len({r["id"] for r in first}), 10)
        self.assertEqual([r["score"] for r in first], sorted((r["score"] for r in first), reverse=True))

    def test_official_ranking_aggregates_and_case_evidence(self):
        docs = load_corpus()
        queries, qrels, _ = benchmark(docs)
        semantic = read_tsv(OUT / "embeddings_rankings.tsv")
        self.assertEqual(len(semantic), 150)
        by_model = {LEXICAL: rankings(read_tsv(ROOT / "results/rankings.tsv"), queries, docs),
                    SEMANTIC: rankings(semantic, queries, docs)}
        comparison, averages, coverage = tables(queries, qrels, by_model)
        self.assertEqual(len(comparison), 30)
        self.assertEqual(len(averages), 12)
        for actual, exp in zip(read_tsv(OUT / "retrieval_comparison.tsv"), comparison, strict=True):
            self.assertEqual((actual["query_id"], actual["model"]), (exp["query_id"], exp["model"]))
            for key in PER_QUERY.values():
                self.assertTrue(0 <= float(actual[key]) <= 1)
                self.assertAlmostEqual(float(actual[key]), exp[key])
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in averages],
                         read_tsv(OUT / "retrieval_averages.tsv"))
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in coverage],
                         read_tsv(OUT / "retrieval_qrels_coverage.tsv"))
        cases = read_tsv(OUT / "retrieval_case_analysis.tsv")
        self.assertGreaterEqual(len({r["query_id"] for r in cases}), 3)
        for row in cases:
            self.assertIn(row["document_id"], docs)
            self.assertEqual(row["title"], docs[row["document_id"]]["title"])
            self.assertTrue(row["interpretation"])

    def test_retrieval_cli_and_menu(self):
        result = cli("--semantic", "--query", "international trade disputes")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(len(result.stdout.splitlines()), 11)
        result = cli("--lexical", "--query", "international trade disputes")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(len(result.stdout.splitlines()), 11)
        result = cli("--retrieval-comparison", "--query-id", "Q03")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("Q03", result.stdout)
        result = cli(input_text="7\n3\n8\n6\n")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("delta_e5_minus_tfidf", result.stdout)


class ClassificationTests(unittest.TestCase):
    def test_resume_restores_optimizer_scheduler_and_rng(self):
        import torch
        from transformers import DistilBertConfig, DistilBertForSequenceClassification

        from stage3 import train_transformer

        tok = load_tokenizer(local_only=True)
        data, _ = prepare(load_partitions()["train"][:4], tok)
        tiny_config = DistilBertConfig(vocab_size=tok.vocab_size, dim=24, hidden_dim=32,
                                     n_layers=1, n_heads=4, num_labels=3)
        config = {"torch_threads": 2, "physical_batch_size": 2}

        def tiny_model(torch):
            torch.manual_seed(0)
            return DistilBertForSequenceClassification(tiny_config)

        def stop_after_first_epoch(examples, epoch):
            if epoch:
                raise InterruptedError("controlled interruption")
            return batches_by_length(examples, epoch)

        with tempfile.TemporaryDirectory() as directory, patch.object(train_transformer, "OUT", Path(directory)):
            with patch.object(train_transformer, "fresh_model", side_effect=tiny_model):
                with patch.object(train_transformer, "batches_by_length", side_effect=stop_after_first_epoch):
                    with self.assertRaises(InterruptedError):
                        train_transformer.train("resumed", RATES["FT01"], data, tok, config)
                self.assertTrue((Path(directory) / "checkpoints/resumed.pt").exists())
                resumed_model, _, resumed, resumed_path = train_transformer.train("resumed", RATES["FT01"], data, tok, config)
                whole_model, _, whole, whole_path = train_transformer.train("uninterrupted", RATES["FT01"], data, tok, config)
                resumed_state = torch.load(resumed_path, weights_only=True)
                whole_state = torch.load(whole_path, weights_only=True)
        self.assertEqual(resumed["optimizer_updates"], whole["optimizer_updates"])
        self.assertEqual(resumed_state["scheduler"], whole_state["scheduler"])
        self.assertTrue(torch.equal(resumed_state["rng"], whole_state["rng"]))
        torch.testing.assert_close(resumed_state["optimizer"], whole_state["optimizer"], rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(resumed_model.state_dict(), whole_model.state_dict(), rtol=1e-6, atol=1e-8)
        self.assertAlmostEqual(resumed["train_loss"], whole["train_loss"], places=6)

    def test_full_training_and_frozen_selection(self):
        p = read_json(OUT / "fine_tuning_protocol.json")
        rows = read_tsv(OUT / "fine_tuning_experiments.tsv")
        manifest = read_json(OUT / "selection.json")
        self.assertEqual(p["split_sizes"], {"train": 1400, "dev": 300, "test": 300})
        self.assertEqual(p["experiments"], RATES)
        self.assertEqual([r["experiment_id"] for r in rows if r["selected"] == "True"], [choose(rows)])
        self.assertEqual(manifest["experiment_id"], choose(rows))
        self.assertEqual(manifest["protocol_sha256"], sha256(OUT / "fine_tuning_protocol.json"))
        self.assertEqual(manifest["experiments_sha256"], sha256(OUT / "fine_tuning_experiments.tsv"))
        for key in ("initial_head_sha256", "initial_encoder_sha256"):
            self.assertEqual(len({r[key] for r in rows}), 1)
        part = load_partitions()
        for row in rows:
            self.assertEqual(int(row["training_documents"]), 1400)
            self.assertEqual(int(row["optimizer_updates"]), 264)
            self.assertNotEqual(row["initial_encoder_sha256"], row["final_encoder_sha256"])
            dev = read_tsv(OUT / f"{row['experiment_id']}_dev_predictions.tsv")
            validate_predictions(dev, part["dev"])
            metrics, _, _ = class_metrics(dev, row["experiment_id"], "DistilBERT", "dev")
            self.assertAlmostEqual(metrics["macro_f1"], float(row["dev_macro_f1"]))

    def test_test_metrics_confusion_and_errors_from_saved_predictions(self):
        manifest = read_json(OUT / "transformer_best/training.json")
        receipt = read_json(OUT / "official_test_receipt.json")
        self.assertEqual(manifest["stats"]["training_documents"], 1700)
        self.assertEqual(manifest["stats"]["optimizer_updates"], 321)
        self.assertNotEqual(manifest["stats"]["initial_encoder_sha256"], manifest["stats"]["final_encoder_sha256"])
        self.assertEqual(receipt["selection_sha256"], sha256(OUT / "selection.json"))
        for filename, digest in manifest["artifact_sha256"].items():
            self.assertEqual(digest, sha256(OUT / "transformer_best" / filename))
        predictions_path = OUT / "classification_predictions.tsv"
        self.assertEqual(receipt["predictions_sha256"], sha256(predictions_path))
        rows = read_tsv(predictions_path)
        part = load_partitions()
        validate_predictions(rows, part["test"])
        self.assertTrue(all(r["split"] == "test" for r in rows))
        metrics, detail, matrix = class_metrics(rows, manifest["selected"], "DistilBERT", "test")
        observed = next(r for r in read_tsv(OUT / "classification_metrics.tsv") if r["split"] == "test")
        for key in METRIC_KEYS:
            self.assertAlmostEqual(float(observed[key]), metrics[key])
        for filename, expected in (("classification_per_class_metrics.tsv", detail),
                                   ("classification_confusion_matrices.tsv", matrix)):
            saved = [r for r in read_tsv(OUT / filename) if r["split"] == "test" and r["model"] == "DistilBERT"]
            self.assertEqual(saved, [{key: str(value) for key, value in r.items()} for r in expected])
        self.assertEqual(sum(r["support"] for r in detail), 300)
        self.assertEqual(sum(sum(r[label] for label in LABELS) for r in matrix), 300)
        compared = read_tsv(OUT / "classification_document_comparison.tsv")
        self.assertEqual(len({r["document_id"] for r in compared}), 300)
        cases = read_tsv(OUT / "classification_error_analysis.tsv")
        errors = sum(r["gold_label"] != r["predicted_label"] for r in rows)
        self.assertGreaterEqual(len({r["document_id"] for r in cases if r["transformer_correct"] == "False"}),
                                min(5, errors))

    def test_transformer_cli_and_final_checkpoint(self):
        result = cli("--transformer", "--text", "Microsoft announced a new AI platform")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertTrue(any(f"Categoría predicha: {label}" in result.stdout for label in LABELS))
        doc_id = load_partitions()["train"][0]["document_id"]
        result = cli("--transformer", "--document-id", doc_id)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        result = cli("--transformer-results")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("EXP_A_046", result.stdout)
        self.assertIn("Matrices de confusión", result.stdout)


if __name__ == "__main__":
    unittest.main()
