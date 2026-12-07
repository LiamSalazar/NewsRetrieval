from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage3"
CORPUS = ROOT / "data/news_raw_corpus.tsv"
PARTITIONS = ROOT / "labeled_documents.tsv"
BODY = "description/body"
LABELS = ("deportes", "finanzas", "tecnologia")
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
SEED = 0
E5 = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")
DISTILBERT = ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_tsv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields or list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_corpus():
    rows = read_tsv(CORPUS)
    documents = {row["id"]: row for row in rows}
    if len(rows) != 2000 or len(documents) != 2000 or "" in documents:
        raise ValueError("El corpus debe contener 2,000 IDs únicos y no vacíos.")
    return documents


def news_text(title, body):
    return re.sub(r"\s+", " ", f"{title} {body}").strip()


def load_partitions():
    documents = load_corpus()
    rows = read_tsv(PARTITIONS)
    expected = {"train": (467, 467, 466), "dev": (100, 100, 100), "test": (100, 100, 100)}
    counts = Counter((row["split"], row["category"]) for row in rows)
    if counts != {(split, label): count for split, sizes in expected.items()
                  for label, count in zip(LABELS, sizes)}:
        raise ValueError("Los tamaños de las particiones o el mapeo de categorías no coinciden.")
    if len(rows) != len(documents) or {row["document_id"] for row in rows} != documents.keys():
        raise ValueError("Las particiones deben cubrir el corpus con IDs disjuntos.")
    for row in rows:
        document = documents[row["document_id"]]
        if row["category"] != document["category"].strip() or row["text"] != news_text(document["title"], document[BODY]):
            raise ValueError(f"Etiqueta o texto distinto del corpus en {row['document_id']}")
    return {split: [row for row in rows if row["split"] == split] for split in expected}


def torch_runtime(threads=4):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Instala las dependencias de requirements-stage3.txt.") from exc
    torch.set_num_threads(threads)
    return torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment(threads=4):
    torch, device = torch_runtime(threads)
    packages = {}
    for pkg in ("torch", "transformers", "tokenizers", "sentence-transformers", "numpy", "pandas",
                "scikit-learn", "accelerate", "safetensors", "huggingface-hub", "scipy", "spacy"):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None
    cpuinfo = Path("/proc/cpuinfo").read_text()
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": re.search(r"^model name\s*:\s*(.*)", cpuinfo, re.M)[1],
            "logical_cpus": len(os.sched_getaffinity(0)), "torch_threads": threads,
            "ram_kib": int(re.search(r"^MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text(), re.M)[1]),
            "disk_free_bytes": shutil.disk_usage(ROOT).free,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "vram_bytes": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
            "cuda": torch.version.cuda, "device": str(device), "precision": "float32", "seed": SEED,
            "packages": packages, "checkpoints": dict((E5, DISTILBERT))}


def validate_predictions(rows, partition):
    gold = {row["document_id"]: row["category"] for row in partition}
    if len(rows) != len(gold) or {row["document_id"]: row["gold_label"] for row in rows} != gold:
        raise ValueError("IDs, etiquetas reales o cantidad de predicciones incompatibles.")
    if any(row["predicted_label"] not in LABEL2ID for row in rows):
        raise ValueError("Hay predicciones fuera de las tres categorías originales.")
