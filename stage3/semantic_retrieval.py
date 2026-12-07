"""Build or load the body-only E5 index."""
from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict

import numpy as np

from .common import (BODY, CORPUS, E5, OUT, environment, load_corpus, read_json, read_tsv,
                     sha256, torch_runtime, write_json, write_tsv)

DIMENSION = 384
MAX_TOKENS = 512
CHUNK = 448
OVERLAP = 64
CONFIG = {"checkpoint": E5[0], "revision": E5[1], "field": BODY,
          "max_tokens": MAX_TOKENS, "dimension": DIMENSION,
          "chunk_content_tokens": CHUNK, "overlap_tokens": OVERLAP,
          "query_prefix": "query: ", "passage_prefix": "passage: ",
          "pooling": "attention-mask mean", "aggregation": "mean of L2-normalized chunks, then L2",
          "empty_body_policy": "one prefix-only chunk", "version": 1}


def chunks(token_ids):
    start = 0
    while True:
        end = min(start + CHUNK, len(token_ids))
        yield start, end, token_ids[start:end]
        if end == len(token_ids):
            return
        start = end - OVERLAP


class E5Encoder:
    def __init__(self, local_only=True, threads=4):
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Instala requirements-stage3.txt para usar E5.") from exc
        self.torch, self.device = torch_runtime(threads)
        options = {"revision": E5[1], "local_files_only": local_only}
        self.tokenizer = AutoTokenizer.from_pretrained(E5[0], **options)
        self.model = AutoModel.from_pretrained(E5[0], use_safetensors=True, **options).to(self.device).eval()
        self.model.requires_grad_(False)
        if self.model.config.hidden_size != DIMENSION or self.tokenizer.model_max_length != MAX_TOKENS:
            raise ValueError("La dimensión o la longitud máxima del checkpoint E5 es incompatible.")
        self.prefixes = {role: self.tokens(CONFIG[f"{role}_prefix"].rstrip()) for role in ("query", "passage")}

    def tokens(self, text):
        return self.tokenizer(text, add_special_tokens=False, truncation=False,
                              verbose=False)["input_ids"]

    def content(self, role, text):
        if not text.strip():
            return []
        prefix = self.prefixes[role]
        ids = self.tokens(CONFIG[f"{role}_prefix"] + text.strip())
        if ids[:len(prefix)] != prefix:
            raise ValueError(f"Tokenización inesperada para el prefijo E5 {role}.")
        return ids[len(prefix):]

    def input_ids(self, role, ids):
        tokens = self.prefixes[role] + ids if ids else self.tokens(CONFIG[f"{role}_prefix"])
        encoded = self.tokenizer.build_inputs_with_special_tokens(tokens)
        if len(encoded) > MAX_TOKENS:
            raise ValueError(f"Entrada E5 de {len(encoded)} tokens. Máximo: {MAX_TOKENS}.")
        return encoded

    def encode(self, sequences):
        batch = self.tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in batch.items()}
        with self.torch.inference_mode():
            states = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).bool()
            pooled = states.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
            return self.torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()

    def query(self, query):
        if not query.strip():
            raise ValueError("Escribe una consulta no vacía.")
        ids = self.content("query", query)
        capacity = MAX_TOKENS - len(self.prefixes["query"]) - self.tokenizer.num_special_tokens_to_add()
        return self.encode([self.input_ids("query", ids[:capacity])])[0]


def validate_matrix(matrix, count):
    if matrix.shape != (count, DIMENSION) or matrix.dtype != np.float32:
        raise ValueError(f"Matriz E5 incompatible: {matrix.shape}, {matrix.dtype}.")
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("El índice E5 contiene valores no finitos o vectores sin normalizar.")


def build(batch_size=16, threads=4):
    if batch_size < 1:
        raise ValueError("El batch debe ser positivo.")
    started = time.perf_counter()
    corpus_hash = sha256(CORPUS)
    documents = load_corpus()
    encoder = E5Encoder(local_only=False, threads=threads)
    sequences = []
    audit = []
    specials = encoder.tokenizer.num_special_tokens_to_add()
    for doc_id, doc in documents.items():
        tokens = encoder.content("passage", doc[BODY])
        full = len(tokens) + specials + len(encoder.prefixes["passage"])
        spans = list(chunks(tokens))
        if spans[0][0] != 0 or spans[-1][1] != len(tokens) or any(
            end - start != OVERLAP for (_, end, _), (start, _, _) in zip(spans, spans[1:])
        ):
            raise RuntimeError(f"Cobertura de chunks incorrecta en {doc_id}.")
        inputs = [encoder.input_ids("passage", part) for _, _, part in spans]
        sequences.extend((doc_id, ids) for ids in inputs)
        audit.append({"document_id": doc_id, "content_tokens": len(tokens), "full_tokens": full,
                      "exceeds_model_limit": full > MAX_TOKENS, "chunk_count": len(inputs),
                      "max_chunk_input_tokens": max(map(len, inputs)), "empty_body": not doc[BODY].strip()})
    sequences.sort(key=lambda item: len(item[1]))
    by_document = defaultdict(list)
    for offset in range(0, len(sequences), batch_size):
        batch = sequences[offset:offset + batch_size]
        vectors = encoder.encode([ids for _, ids in batch])
        for (doc_id, _), vector in zip(batch, vectors):
            by_document[doc_id].append(vector)
        if offset % (batch_size * 20) == 0:
            print(f"E5: {min(offset + len(batch), len(sequences))}/{len(sequences)} chunks", flush=True)
    matrix = np.stack([np.mean(by_document[doc_id], axis=0) for doc_id in documents])
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    validate_matrix(matrix, len(documents))
    if sha256(CORPUS) != corpus_hash:
        raise RuntimeError("El corpus cambió durante la generación del índice.")
    OUT.mkdir(parents=True, exist_ok=True)
    temp = OUT / "document_embeddings.tmp.npy"
    matrix_path = OUT / "document_embeddings.npy"
    np.save(temp, matrix, allow_pickle=False)
    temp.replace(matrix_path)
    id_path = OUT / "embedding_document_ids.tsv"
    write_tsv(id_path, [{"document_id": doc_id} for doc_id in documents])
    write_tsv(OUT / "embedding_chunk_audit.tsv", audit)
    lengths = [row["content_tokens"] for row in audit]
    info = environment(threads)
    write_json(OUT / "embedding_metadata.json", {
        **CONFIG, "documents": len(documents), "chunks": len(sequences), "corpus_sha256": corpus_hash,
        "matrix_sha256": sha256(matrix_path), "ids_sha256": sha256(id_path),
        "tokenizer": type(encoder.tokenizer).__name__, "device": info["device"],
        "precision": info["precision"], "versions": info["packages"], "batch_size": batch_size,
        "torch_threads": threads, "generation_seconds": time.perf_counter() - started,
        "empty_bodies": sum(row["empty_body"] for row in audit),
        "over_limit": sum(row["exceeds_model_limit"] for row in audit),
        "chunk_distribution": dict(Counter(str(row["chunk_count"]) for row in audit)),
        "content_tokens": {"mean": float(np.mean(lengths)), "median": float(np.median(lengths)),
                           "max": max(lengths), "percentiles": {str(p): float(np.percentile(lengths, p))
                                                               for p in (0, 25, 50, 75, 90, 95, 99, 100)}}})


class SemanticIndex:
    def __init__(self, directory=OUT):
        self.documents = load_corpus()
        meta = read_json(directory / "embedding_metadata.json")
        path = directory / "document_embeddings.npy"
        id_path = directory / "embedding_document_ids.tsv"
        if any(meta.get(k) != v for k, v in CONFIG.items()) or meta.get("corpus_sha256") != sha256(CORPUS):
            raise ValueError("Índice E5 incompatible con el corpus, checkpoint, campo o chunking.")
        if meta.get("matrix_sha256") != sha256(path) or meta.get("ids_sha256") != sha256(id_path):
            raise ValueError("Los archivos del índice E5 cambiaron desde su generación.")
        self.ids = [r["document_id"] for r in read_tsv(id_path)]
        if self.ids != list(self.documents):
            raise ValueError("El orden de IDs del índice E5 difiere del corpus.")
        self.matrix = np.load(path, allow_pickle=False)
        validate_matrix(self.matrix, len(self.ids))
        self.encoder = None

    def search(self, query, top_k=10):
        if not 1 <= top_k <= len(self.ids):
            raise ValueError("Cantidad de resultados inválida.")
        if not query.strip():
            raise ValueError("Escribe una consulta no vacía.")
        if self.encoder is None:
            self.encoder = E5Encoder()
        scores = self.matrix @ self.encoder.query(query)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [dict(self.documents[self.ids[i]], rank=rank, score=float(scores[i]))
                for rank, i in enumerate(order, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    build(args.batch_size, args.threads)


if __name__ == "__main__":
    main()
