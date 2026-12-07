"""Local Stage III demo: persisted index, checkpoint, and experimental tables."""
from __future__ import annotations

from functools import lru_cache

from .common import BODY, DISTILBERT, LABELS, OUT, ROOT, load_corpus, news_text, read_tsv, torch_runtime


@lru_cache(maxsize=1)
def documents():
    return load_corpus()


@lru_cache(maxsize=1)
def semantic_index():
    from .semantic_retrieval import SemanticIndex

    return SemanticIndex()


def retrieval(query, semantic):
    if not query.strip():
        raise ValueError("Escribe una consulta no vacía.")
    if semantic:
        return semantic_index().search(query)
    from retrieval import search_news

    hits = search_news(query, "body", 1, "tfidf")
    return [dict(documents()[row["id"]], rank=rank, score=row["score"])
            for rank, row in enumerate(hits, 1)]


@lru_cache(maxsize=1)
def classifier():
    from transformers import DataCollatorWithPadding

    from .evaluate_classifier import final_checkpoint

    _, device = torch_runtime()
    tokenizer, model, _ = final_checkpoint()
    return tokenizer, model.to(device), DataCollatorWithPadding(tokenizer), device


def classify(*, text=None, document_id=None):
    from .train_transformer import MAX_LENGTH, predict

    if (text is None) == (document_id is None):
        raise ValueError("Indica exactamente un texto o un ID de noticia.")
    if document_id is not None:
        if document_id not in documents():
            raise ValueError(f"ID de noticia inexistente: {document_id}")
        row = documents()[document_id]
        text = news_text(row["title"], row[BODY])
    if not text.strip():
        raise ValueError("Escribe un texto no vacío.")
    tok, model, collator, device = classifier()
    ids = tok(text.strip(), max_length=MAX_LENGTH, truncation=True)["input_ids"]
    logits = predict(model, [{"input_ids": ids}], collator, device, 1)
    return LABELS[logits[0].argmax()]


def print_hits(hits):
    print("Rank\tDocument ID\tTítulo\tScore\tFragmento")
    for row in hits:
        excerpt = news_text("", row[BODY])[:180]
        print(f"{row['rank']}\t{row['id']}\t{row['title']}\t{row['score']:.6f}\t{excerpt}")


def print_classification(**kwargs):
    label = classify(**kwargs)
    print(f"Categoría predicha: {label}\nModelo: {DISTILBERT[0]} (Etapa III)")


def show_table(path, columns=None, predicate=None):
    rows = read_tsv(path)
    rows = [row for row in rows if predicate is None or predicate(row)]
    if not rows:
        raise ValueError(f"No hay filas para la selección en {path.name}.")
    keys = columns or list(rows[0])
    print("\t".join(keys))
    for row in rows:
        print("\t".join(row[key] for key in keys))


def retrieval_comparison(query_id=None):
    if query_id is None:
        show_table(OUT / "retrieval_averages.tsv")
        return
    qid = query_id.strip().upper()
    select = lambda row: row["query_id"] == qid
    show_table(OUT / "retrieval_comparison.tsv", predicate=select)
    for name, path in (("TF-IDF", ROOT / "results/rankings.tsv"), ("E5", OUT / "embeddings_rankings.tsv")):
        print(f"\n{name}")
        hits = [dict(documents()[row["document_id"]], rank=int(row["rank"]), score=float(row["score"]))
                for row in read_tsv(path) if select(row)]
        print_hits(hits)


def transformer_results():
    for label, filename in (("Comparación", "classification_comparison.tsv"),
                            ("Métricas por clase", "classification_per_class_metrics.tsv"),
                            ("Matrices de confusión", "classification_confusion_matrices.tsv")):
        print(f"\n{label}")
        show_table(OUT / filename)


def menu():
    while True:
        print("\n=== ETAPA III ===\n1. Recuperación léxica\n2. Recuperación semántica"
              "\n3. Comparación global y por dificultad\n4. Comparación y rankings por consulta"
              "\n5. Clasificar noticia por ID\n6. Clasificar texto\n7. Métricas supervisadas"
              "\n8. Volver")
        try:
            option = input("Opción: ").strip()
            if option in {"1", "2"}:
                print_hits(retrieval(input("Consulta: "), semantic=option == "2"))
            elif option == "3":
                retrieval_comparison()
            elif option == "4":
                retrieval_comparison(input("Query ID: "))
            elif option == "5":
                print_classification(document_id=input("Document ID: ").strip())
            elif option == "6":
                print_classification(text=input("Texto: "))
            elif option == "7":
                transformer_results()
            elif option == "8":
                return
            else:
                print("Opción inválida.")
        except EOFError:
            return
        except ModuleNotFoundError as exc:
            print(f"Instala requirements-stage3.txt. Falta {exc.name}.")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Problema en Etapa III: {exc}")
