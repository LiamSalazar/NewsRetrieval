"""Attach reviewed observations to the official experiment evidence."""
from __future__ import annotations

import argparse
from collections import Counter

from .audit import LEXICAL
from .common import OUT, read_tsv, write_tsv
from .evaluate_retrieval import PER_QUERY, SEMANTIC

RETRIEVAL_NOTES = {
    "Q03": ("mejora", {
        "N8002e77bdcfaa28419f1": "El cuerpo contiene «international exchange» en una noticia de vigilancia digital, mientras que la consulta pide reglas para el comercio internacional.",
        "N2d3a1cef5cea1361fb72": "La pieza describe la posible reanudación de las negociaciones comerciales de Doha. E5 la devuelve octava, dentro de tres positivos de grado 2 que TF-IDF dejó fuera.",
        "N407ce56672cfa057a9f3": "El primer resultado de E5 describe consolidación gubernamental de datos. La coincidencia en el contexto estatal no satisface la necesidad de acuerdos o reglas comerciales; el documento es irrelevante.",
    }),
    "Q08": ("deterioro", {
        "Ne21babb2a54f28a0f720": "Australia otorga visas humanitarias a cinco futbolistas iraníes. El caso conecta fútbol y decisiones de gobierno. Es el único positivo de TF-IDF, en posición 2.",
        "N067c55f3ab4d13725c08": "E5 sitúa primero un litigio de vigilancia que trata libertad de expresión e inmigración. El tema de derechos es común, pero el objeto de la noticia es un sistema de vigilancia.",
        "N54367756a22503cb9987": "Una demanda sobre el uso de la camiseta 24 en la selección brasileña relaciona fútbol, identidad y derechos. E5 conserva un positivo de grado 2, que aparece recién en posición 6.",
    }),
    "Q10": ("sin mejora en P@10, R@10, F1@10 y RR", {
        "N2424a5f42dffd5e5daea": "La sanción por manipulación de la pelota sube del puesto 10 al 1. Ambos métodos recuperan tres positivos y empiezan con grado 2. El orden afecta el nDCG aunque permanezca el número de aciertos.",
        "Ncb384be212c8be08d9b9": "El conflicto entre Bangladesh e India por la sede de partidos de la Copa Mundial T20 encabeza TF-IDF y sale del top 10 de E5.",
        "N81d666077c6c69476720": "La crónica de la victoria de India ante Inglaterra ocupa el cuarto puesto de E5 y recibe grado 1. Las noticias centradas en las sanciones y la disputa política reciben grado 2.",
    }),
    "Q15": ("mejora", {
        "N067c55f3ab4d13725c08": "El primer resultado de E5 trata un litigio sobre vigilancia en redes sociales ligada al estatus migratorio y relaciona el monitoreo con una impugnación concreta.",
        "Nd5cc544cd6b85a9bce5f": "El segundo resultado de E5 describe un proyecto europeo de intervención de teléfonos revelado en un informe. Este positivo de grado 2 queda fuera del top 10 léxico.",
        "Ndcf2809f91c968d32407": "La entrevista a Danny O’Brien de EFF aparece novena en TF-IDF y es su único positivo. E5 devuelve siete positivos y adelanta el primer acierto del puesto 9 al 1.",
    }),
}


def retrieval_cases():
    rows = read_tsv(OUT / "retrieval_ranked_evidence.tsv")
    ranks = {(r["query_id"], r["model"], r["document_id"]): r for r in rows}
    metrics = {(r["query_id"], r["model"]): r for r in read_tsv(OUT / "retrieval_comparison.tsv")}
    result = []
    for qid, (outcome, observations) in RETRIEVAL_NOTES.items():
        delta = {f"delta_{key}": float(metrics[qid, SEMANTIC][key]) - float(metrics[qid, LEXICAL][key])
                 for key in PER_QUERY.values()}
        for doc_id, note in observations.items():
            old = ranks.get((qid, LEXICAL, doc_id), {})
            new = ranks.get((qid, SEMANTIC, doc_id), {})
            document = new or old
            result.append({"query_id": qid, "query": document["query"], "outcome": outcome,
                           "document_id": doc_id, "rank_tfidf": old.get("rank", ""),
                           "rank_e5": new.get("rank", ""), "qrel_grade": document["qrel_grade"],
                           **delta, "title": document["title"], "excerpt": document["excerpt"],
                           "interpretation": note})
    write_tsv(OUT / "retrieval_case_analysis.tsv", result)



def classification_cases():
    evidence = {row["document_id"]: row for row in read_tsv(OUT / "classification_case_evidence.tsv")}
    annotations = read_tsv(OUT / "classification_case_notes.tsv")
    rows = [{**evidence[row["document_id"]], "interpretation": row["interpretation"]} for row in annotations]
    covered = Counter(r["status"] for r in rows)
    counts = Counter(r["status"] for r in evidence.values())
    errors = counts["transformer_worse"] + counts["both_wrong"]
    fields = ("document_id", "gold_label", "logistic_regression", "transformer", "baseline_correct",
              "transformer_correct", "status", "title", "excerpt", "discarded_tokens", "interpretation")
    if covered["transformer_worse"] + covered["both_wrong"] < min(5, errors):
        raise ValueError("Faltan observaciones de documentos mal clasificados por DistilBERT.")
    for key in ("transformer_improved", "transformer_worse"):
        if counts[key] and not covered[key]:
            raise ValueError(f"Falta un caso representativo de {key}.")
    if len({r["document_id"] for r in rows}) != len(rows):
        raise ValueError("Hay observaciones cualitativas repetidas.")
    write_tsv(OUT / "classification_error_analysis.tsv", rows, fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["retrieval", "classification"])
    if parser.parse_args().task == "retrieval":
        retrieval_cases()
    else:
        classification_cases()
