"""Compare the frozen Stage I ranking with the Stage III cosine ranking."""
from __future__ import annotations

import argparse
import statistics

from evaluation import METRICS, NEED_BY_QUERY, _load_review_map, calculate_metrics

from .audit import LEXICAL, benchmark, rankings
from .common import OUT, ROOT, load_corpus, read_tsv, write_tsv

SEMANTIC = "stage3_multilingual_e5_small"
PER_QUERY = dict(zip(METRICS, ("P_at_10", "R_at_10", "F1_at_10", "RR", "nDCG_at_10")))
AVERAGE = ["P_at_10", "R_at_10", "F1_at_10", "MRR", "nDCG_at_10"]
DIFFICULTIES = {"1": "Easy", "2": "Medium", "3": "Hard"}


def tables(queries, qrels, rankings_by_model):
    comparison = []
    coverage = []
    review = _load_review_map(ROOT / "data/pool_human_review.tsv")
    for q in queries:
        qid = q["query_id"]
        relevant = qrels[qid]
        for model, groups in rankings_by_model.items():
            ids = [row["document_id"] for row in groups[qid]]
            metrics = calculate_metrics(ids, relevant)
            comparison.append({"query_id": qid, "model": model,
                               **{PER_QUERY[key]: val for key, val in metrics.items()}})
            outside = [doc_id for doc_id in ids if doc_id not in relevant]
            negative = [doc_id for doc_id in outside if review.get((NEED_BY_QUERY[qid], doc_id), {}).get("grade") == 0]
            coverage.append({"query_id": qid, "model": model, "outside_positive_qrels": len(outside),
                             "confirmed_negative_in_review": len(negative),
                             "unjudged_after_review": len(outside) - len(negative)})
    averages = []
    for name in ("Global", *DIFFICULTIES.values()):
        ids = {q["query_id"] for q in queries if name == "Global" or DIFFICULTIES[q["difficulty_level"]] == name}
        by_model = {}
        for model in rankings_by_model:
            subset = [row for row in comparison if row["query_id"] in ids and row["model"] == model]
            by_model[model] = {key: statistics.mean(r[old] for r in subset)
                               for key, old in zip(AVERAGE, PER_QUERY.values())}
            averages.append({"difficulty": name, "query_count": len(ids), "model": model, **by_model[model]})
        averages.append({"difficulty": name, "query_count": len(ids), "model": "delta_e5_minus_tfidf",
                         **{key: by_model[SEMANTIC][key] - by_model[LEXICAL][key] for key in AVERAGE}})
    return comparison, averages, coverage


def run(reuse_rankings=False):
    from .semantic_retrieval import SemanticIndex

    docs = load_corpus()
    queries, qrels, _ = benchmark(docs)
    review = _load_review_map(ROOT / "data/pool_human_review.tsv")
    path = OUT / "embeddings_rankings.tsv"
    if reuse_rankings:
        semantic = read_tsv(path)
    else:
        index = SemanticIndex()
        semantic = [{"query_id": q["query_id"], "document_id": row["id"],
                     "rank": row["rank"], "score": row["score"]}
                    for q in queries for row in index.search(q["query"])]
    lexical = read_tsv(ROOT / "results/rankings.tsv")
    by_model = {LEXICAL: rankings(lexical, queries, docs), SEMANTIC: rankings(semantic, queries, docs)}
    comparison, averages, coverage = tables(queries, qrels, by_model)
    if not reuse_rankings:
        write_tsv(path, semantic, ["query_id", "document_id", "rank", "score"])
    write_tsv(OUT / "retrieval_comparison.tsv", comparison)
    write_tsv(OUT / "retrieval_averages.tsv", averages)
    write_tsv(OUT / "retrieval_qrels_coverage.tsv", coverage)
    evidence = []
    for q in queries:
        qid = q["query_id"]
        for model, groups in by_model.items():
            for row in groups[qid]:
                doc_id = row["document_id"]
                doc = docs[doc_id]
                # qrels only store positive grades; the review map is the
                # authoritative source for explicit zero judgments.
                grade = qrels[qid].get(doc_id)
                if grade is None:
                    audit = review.get((NEED_BY_QUERY[qid], doc_id))
                    if audit is None:
                        raise ValueError(f"Resultado sin juicio explícito: {qid}/{doc_id}")
                    grade = audit["grade"]
                evidence.append({"query_id": qid, "query": q["query"], "model": model,
                                 "rank": row["rank"], "document_id": doc_id, "score": row["score"],
                                 "qrel_grade": grade, "title": doc["title"],
                                 "excerpt": doc["description/body"][:300]})
    write_tsv(OUT / "retrieval_ranked_evidence.tsv", evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-rankings", action="store_true")
    run(parser.parse_args().reuse_rankings)


if __name__ == "__main__":
    main()
