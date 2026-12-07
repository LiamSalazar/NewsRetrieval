"""Run both train/dev experiments, or refit the frozen winner on train+dev."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import random
import time

import numpy as np
from sklearn.metrics import log_loss

from .common import (CORPUS, DISTILBERT, LABEL2ID, LABELS, OUT, PARTITIONS, SEED,
                     environment, load_partitions, read_json, read_tsv, sha256, torch_runtime,
                     write_json, write_tsv)

MAX_LENGTH = 512
EPOCHS = 3
BATCH = 16
WEIGHT_DECAY = 0.01
WARMUP = 0.1
RATES = {"FT01": 2e-5, "FT02": 3e-5}
MODEL = "DistilBERT"


def load_tokenizer(local_only=False):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(DISTILBERT[0], revision=DISTILBERT[1],
                                         local_files_only=local_only)


def prepare(rows, tokenizer):
    result = []
    audit = []
    for row in rows:
        ids = tokenizer(row["text"], add_special_tokens=False, truncation=False,
                        verbose=False)["input_ids"]
        model_ids = tokenizer.build_inputs_with_special_tokens(ids[:MAX_LENGTH - 2])
        full_length = len(ids) + tokenizer.num_special_tokens_to_add()
        if not 2 <= len(model_ids) <= MAX_LENGTH or len(model_ids) != min(full_length, MAX_LENGTH):
            raise ValueError(f"Longitud incompatible en {row['document_id']}")
        result.append({"input_ids": model_ids, "labels": LABEL2ID[row["category"]]})
        audit.append({"document_id": row["document_id"], "split": row["split"],
                      "original_tokens": full_length, "used_tokens": len(model_ids),
                      "truncated": full_length > MAX_LENGTH, "discarded_tokens": full_length - len(model_ids)})
    return result, audit


def protocol(partitions, physical_batch, threads):
    if physical_batch < 1 or BATCH % physical_batch:
        raise ValueError(f"El batch físico debe ser un divisor positivo de {BATCH}.")
    if threads < 1:
        raise ValueError("Se requiere al menos un hilo de PyTorch.")
    info = environment(threads)
    return {"checkpoint": DISTILBERT[0], "checkpoint_revision": DISTILBERT[1],
            "label2id": LABEL2ID, "seed": SEED, "epochs": EPOCHS, "max_length": MAX_LENGTH,
            "padding": "dynamic", "truncation": "right, with special tokens, title first",
            "effective_batch_size": BATCH, "physical_batch_size": physical_batch,
            "gradient_accumulation_steps": BATCH // physical_batch, "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP, "optimizer": "AdamW, betas=(0.9,0.999), eps=1e-8, no decay for bias/LayerNorm",
            "schedule": "linear warmup floor(0.1 * total updates), then linear decay",
            "max_grad_norm": 1.0,
            "sampling": "seeded shuffle, sort by length within pools of 128, shuffle batches",
            "device": info["device"], "precision": info["precision"], "torch_threads": threads,
            "versions": info["packages"], "experiments": RATES,
            "partition_sha256": sha256(PARTITIONS), "corpus_sha256": sha256(CORPUS),
            "partition_id_sha256": {
                split: hashlib.sha256("\n".join(r["document_id"] for r in rows).encode()).hexdigest()
                for split, rows in partitions.items()},
            "split_sizes": {split: len(rows) for split, rows in partitions.items()},
            "selection": "maximum dev_macro_f1 after epoch 3; ties use FT01",
            "refit": "fresh pretrained initialization; 3 epochs on train + dev; no validation split",
            "test": "only after completed final checkpoint and smoke inference on train"}


def freeze(path, info):
    if path.exists():
        if read_json(path) != info:
            raise ValueError(f"El protocolo congelado en {path} es incompatible.")
    else:
        write_json(path, info)


def batches_by_length(examples, epoch):
    rng = random.Random(SEED + epoch)
    indices = list(range(len(examples)))
    rng.shuffle(indices)
    batches = []
    for start in range(0, len(indices), BATCH * 8):
        pool = sorted(indices[start:start + BATCH * 8], key=lambda i: len(examples[i]["input_ids"]))
        batches.extend(pool[i:i + BATCH] for i in range(0, len(pool), BATCH))
    rng.shuffle(batches)
    return batches


def fresh_model(torch):
    from transformers import AutoModelForSequenceClassification

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        DISTILBERT[0], revision=DISTILBERT[1], use_safetensors=True,
        num_labels=len(LABELS), label2id=LABEL2ID, id2label=dict(enumerate(LABELS)))
    if not all(param.requires_grad for param in model.parameters()):
        raise RuntimeError("El encoder y la cabeza deben tener gradientes habilitados.")
    return model


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def predict(model, examples, collator, device, batch_size):
    import torch

    if not examples:
        raise ValueError("No hay documentos para inferencia.")
    logits = np.empty((len(examples), len(LABELS)), dtype=np.float32)
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]))
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch = order[start:start + batch_size]
            inputs = collator([{k: v for k, v in examples[i].items() if k != "labels"} for i in batch])
            values = model(**{k: v.to(device) for k, v in inputs.items()}).logits.cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError("La inferencia generó logits no finitos.")
            logits[batch] = values
    return logits


def train(name, rate, data, tok, config, final=False):
    from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

    torch, device = torch_runtime(config["torch_threads"])
    torch.use_deterministic_algorithms(True)
    model = fresh_model(torch).to(device)
    encoder_weight = model.distilbert.transformer.layer[0].attention.q_lin.weight
    initial_encoder = fingerprint(encoder_weight)
    initial_head = fingerprint(model.classifier.weight)
    collator = DataCollatorWithPadding(tok)
    named = list(model.named_parameters())
    decay = lambda key: not key.endswith(".bias") and "layer_norm" not in key.lower() and "layernorm" not in key.lower()
    optimizer = torch.optim.AdamW([
        {"params": [p for key, p in named if decay(key)], "weight_decay": WEIGHT_DECAY},
        {"params": [p for key, p in named if not decay(key)], "weight_decay": 0.0},
    ], lr=rate)
    total_steps = EPOCHS * math.ceil(len(data) / BATCH)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * total_steps), total_steps)
    physical = config["physical_batch_size"]
    path = OUT / "checkpoints" / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    epoch_start, step_start, updates, train_seconds, epoch_loss, seen = 0, 0, 0, 0.0, 0.0, 0
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config or state["rate"] != rate:
            raise ValueError(f"Checkpoint incompatible en {path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        epoch_start, step_start, updates = state["epoch"], state["step"], state["updates"]
        train_seconds, epoch_loss, seen, history = state["seconds"], state["loss"], state["seen"], state["history"]
        del state
    clock = time.perf_counter()
    for epoch in range(epoch_start, EPOCHS):
        model.train()
        indices = batches_by_length(data, epoch)
        for step, batch in enumerate(indices[step_start:], step_start + 1):
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(batch), physical):
                micro = batch[start:start + physical]
                inputs = collator([data[i] for i in micro])
                loss = model(**{k: v.to(device) for k, v in inputs.items()}).loss
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise RuntimeError(f"Loss no finita en {name}, época {epoch + 1}, paso {step}.")
                (loss * (len(micro) / len(batch))).backward()
                epoch_loss += value * len(micro)
                seen += len(micro)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            updates += 1
            end_epoch = step == len(indices)
            if end_epoch:
                if seen != len(data):
                    raise RuntimeError("Conteo de documentos entrenados incompatible.")
                history.append({"epoch": epoch + 1, "train_loss": epoch_loss / seen,
                                "optimizer_updates": updates, "learning_rate_after_epoch": scheduler.get_last_lr()[0],
                                "training_seconds": train_seconds + time.perf_counter() - clock})
                print(f"{name} {history[-1]}", flush=True)
                epoch_loss, seen = 0.0, 0
            if step % 22 == 0 or end_epoch:
                write_tsv(OUT / f"{name}_training.tsv", history,
                          ["epoch", "train_loss", "optimizer_updates", "learning_rate_after_epoch", "training_seconds"])
                state = {"config": config, "rate": rate, "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                         "rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                         "epoch": epoch + int(end_epoch), "step": 0 if end_epoch else step,
                         "updates": updates, "seconds": train_seconds + time.perf_counter() - clock,
                         "loss": epoch_loss, "seen": seen, "history": history}
                temp = path.with_suffix(".tmp")
                torch.save(state, temp)
                temp.replace(path)
                del state
            if step % 11 == 0:
                print(f"{name} época {epoch + 1} batch {step}/{len(indices)}, updates={updates}", flush=True)
        step_start = 0
    encoder_hash = fingerprint(encoder_weight)
    if updates != total_steps or encoder_hash == initial_encoder or len(history) != EPOCHS:
        raise RuntimeError("El ajuste no completó las actualizaciones esperadas del encoder.")
    stats = {"epochs": len(history), "optimizer_updates": updates,
             "train_loss": history[-1]["train_loss"], "training_seconds": history[-1]["training_seconds"],
             "initial_encoder_sha256": initial_encoder, "final_encoder_sha256": encoder_hash,
             "initial_head_sha256": initial_head, "training_documents": len(data)}
    if final:
        dest = OUT / "transformer_best"
        temp = OUT / ".transformer_best.tmp"
        model.save_pretrained(temp, safe_serialization=True)
        tok.save_pretrained(temp)
        artifact_hashes = {file.name: sha256(file) for file in sorted(temp.iterdir())
                           if file.is_file() and file.name != "training.json"}
        write_json(temp / "training.json", {"selected": name.removesuffix("_refit"), "stats": stats,
                                           "protocol": config, "artifact_sha256": artifact_hashes,
                                           "weights_sha256": artifact_hashes["model.safetensors"]})
        temp.rename(dest)
    return model, collator, stats, path


def prediction_rows(rows, logits, split, exp):
    if logits.shape != (len(rows), len(LABELS)):
        raise ValueError("Las dimensiones de predicción no coinciden con los documentos.")
    return [{"document_id": row["document_id"], "gold_label": row["category"],
             "predicted_label": LABELS[index], "split": split, "model": MODEL, "experiment_id": exp}
            for row, index in zip(rows, logits.argmax(axis=1))]


def choose(experiments):
    if len(experiments) != 2 or {r["experiment_id"] for r in experiments} != RATES.keys():
        raise ValueError("La selección exige FT01 y FT02.")
    return min(experiments, key=lambda r: (-float(r["dev_macro_f1"]), r["experiment_id"]))["experiment_id"]


def run(mode, physical_batch, threads):
    from train_classifier import aggregate_metrics

    partitions = load_partitions()
    config = protocol(partitions, physical_batch, threads)
    protocol_path = OUT / "fine_tuning_protocol.json"
    if mode == "refit" and not protocol_path.exists():
        raise FileNotFoundError("Primero ejecuta el ajuste comparativo y congela la selección.")
    freeze(protocol_path, config)
    tok = load_tokenizer()
    prepared = {}
    audit = []
    for split, rows in partitions.items():
        examples, split_audit = prepare(rows, tok)
        if split != "test":
            prepared[split] = examples
        audit.extend(split_audit)
    write_tsv(OUT / "tokenization_audit.tsv", audit)
    if mode == "refit":
        selection = read_json(OUT / "selection.json")
        if selection["protocol_sha256"] != sha256(protocol_path):
            raise ValueError("El manifiesto de selección no corresponde al protocolo.")
        winner = selection["experiment_id"]
        experiments_path = OUT / "fine_tuning_experiments.tsv"
        if (selection["experiments_sha256"] != sha256(experiments_path)
                or winner != choose(read_tsv(experiments_path))):
            raise ValueError("Los experimentos cambiaron después de fijar la selección.")
        dest = OUT / "transformer_best"
        if dest.exists():
            manifest = read_json(dest / "training.json")
            if (manifest["selected"] != winner or manifest["protocol"] != config
                    or manifest["weights_sha256"] != sha256(dest / "model.safetensors")):
                raise ValueError("Checkpoint definitivo incompatible con la selección congelada.")
            write_json(OUT / "final_training.json", manifest["stats"])
            return
        _, _, stats, path = train(f"{winner}_refit", RATES[winner],
                                  prepared["train"] + prepared["dev"], tok, config, final=True)
        write_json(OUT / "final_training.json", stats)
        path.unlink()
        return
    experiments = []
    for name, rate in RATES.items():
        stats_path = OUT / f"{name}_result.json"
        pred_path = OUT / f"{name}_dev_predictions.tsv"
        if stats_path.exists():
            stats = read_json(stats_path)
            if (stats["protocol_sha256"] != sha256(protocol_path)
                    or stats["dev_predictions_sha256"] != sha256(pred_path)):
                raise ValueError(f"El registro de {name} cambió desde su evaluación.")
            experiments.append(stats)
            continue
        model, collator, stats, path = train(name, rate, prepared["train"], tok, config)
        _, device = torch_runtime(threads)
        logits = predict(model, prepared["dev"], collator, device, physical_batch)
        dev = prediction_rows(partitions["dev"], logits, "dev", name)
        write_tsv(pred_path, dev)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        gold = [r["gold_label"] for r in dev]
        metrics = aggregate_metrics(name, MODEL, "dev", gold, [r["predicted_label"] for r in dev])
        stats = {"experiment_id": name, "checkpoint": DISTILBERT[0], "max_length": MAX_LENGTH,
                 "learning_rate": rate, "epochs": EPOCHS, "batch_size": BATCH, "seed": SEED,
                 "dev_macro_f1": metrics["macro_f1"], "selected": False,
                 **{f"dev_{key}": metrics[key] for key in ("accuracy", "macro_precision", "macro_recall")},
                 "dev_loss": log_loss([LABEL2ID[y] for y in gold], probs, labels=list(range(len(LABELS)))),
                 **{key: config[key] for key in ("physical_batch_size", "gradient_accumulation_steps",
                     "effective_batch_size", "weight_decay", "warmup_ratio", "checkpoint_revision",
                     "device", "precision")},
                 **stats, "protocol_sha256": sha256(protocol_path), "dev_predictions_sha256": sha256(pred_path)}
        write_json(stats_path, stats)
        experiments.append(stats)
        path.unlink()
        del model
        print(f"{name} dev_macro_f1={stats['dev_macro_f1']:.9f}", flush=True)
    for key in ("initial_encoder_sha256", "initial_head_sha256"):
        if len({row[key] for row in experiments}) != 1:
            raise RuntimeError(f"Las inicializaciones de entrenamiento difieren en {key}.")
    winner = choose(experiments)
    for row in experiments:
        row["selected"] = row["experiment_id"] == winner
    exp_path = OUT / "fine_tuning_experiments.tsv"
    write_tsv(exp_path, experiments)
    freeze(OUT / "selection.json", {"experiment_id": winner,
           "dev_macro_f1": {row["experiment_id"]: row["dev_macro_f1"] for row in experiments},
           "learning_rate": RATES[winner], "seed": SEED, "refit": config["refit"],
           "checkpoint": DISTILBERT[0], "checkpoint_revision": DISTILBERT[1],
           "partition_sha256": config["partition_sha256"], "partition_id_sha256": config["partition_id_sha256"],
           "protocol_sha256": sha256(protocol_path), "experiments_sha256": sha256(exp_path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev", "refit"])
    parser.add_argument("--physical-batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Ya se está ejecutando otro ajuste de Etapa III.") from exc
        run(args.mode, args.physical_batch, args.threads)


if __name__ == "__main__":
    main()
