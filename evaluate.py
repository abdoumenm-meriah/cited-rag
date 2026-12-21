"""Evaluate the same held-out questions across all retrieval configurations."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from rag import Models, Search, config, corpus, supported


def load_questions(path, docs, split):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    selected = []
    for row in rows:
        if row["split"] not in ("dev", "test"):
            raise ValueError("invalid split")
        question = row["question"].strip().casefold()
        if question and question in seen:
            raise ValueError(f"duplicate question at {row['id']}")
        if question:
            seen.add(question)
        if row["split"] != split:
            continue
        if not question:
            raise ValueError(f"write your question in {row['id']} before evaluation")
        if row["kind"] == "unanswerable":
            if any(row[k] for k in ("passage", "answer", "source_id")):
                raise ValueError(row["id"])
        else:
            if (
                not row["answer"].strip()
                or not row["passage"].strip()
                or row["passage"] not in docs.get(row["source_id"], {}).get("text", "")
            ):
                raise ValueError(f"invalid reference in {row['id']}")
        selected.append(row)
    if not selected or len({r["id"] for r in selected}) != len(selected):
        raise ValueError("missing or duplicate IDs")
    return selected


def score(row, result, docs):
    def gold(p):
        return bool(p and p["id"] == row["source_id"] and row["passage"] in p["text"])

    rank = next((i for i, p in enumerate(result["retrieved"], 1) if gold(p)), 0)
    answered = result["citation"] is not None
    positive = row["kind"] != "unanswerable"
    return dict(
        id=row["id"],
        positive=positive,
        rank=rank,
        answered=answered,
        exact_support=supported(result, docs) if answered else None,
        correct_evidence=gold(result["citation"]) if positive else not answered,
        expected=row["answer"],
        returned=result["answer"],
        citation=result["citation"],
    )


def summarize(rows):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    answered = [r for r in rows if r["answered"]]
    return dict(
        recall_at_k=mean(bool(r["rank"]) for r in pos) if pos else None,
        mrr_at_k=mean(1 / r["rank"] if r["rank"] else 0 for r in pos) if pos else None,
        quote_faithfulness=mean(r["exact_support"] for r in answered)
        if answered
        else None,
        gold_evidence=mean(r["correct_evidence"] for r in pos) if pos else None,
        correct_refusal=mean(not r["answered"] for r in neg) if neg else None,
        answered=len(answered),
        p50_ms=median(r["ms"] for r in rows),
        p95_ms=sorted(r["ms"] for r in rows)[(95 * len(rows) - 1) // 100],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "dev"], default="dev")
    parser.add_argument("--questions", type=Path, default=Path("questions.csv"))
    args = parser.parse_args()
    docs = corpus()
    rows = load_questions(args.questions, docs, args.split)
    cfg = config()
    models = Models(cfg)
    out = Path("results") / args.split
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        config=cfg,
        corpus_sha256=hashlib.sha256(
            Path("data/corpus.jsonl").read_bytes()
        ).hexdigest(),
        questions_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest(),
    )
    (out / "run.json").write_text(json.dumps(metadata, indent=2))
    report = []
    failures = []
    for size in (48, 96):
        index = Search(docs, {**cfg, "size": size}, models)
        for mode, rerank in itertools.product(
            ("bm25", "dense", "hybrid"), (False, True)
        ):
            tag = f"{size}-{mode}-{int(rerank)}"
            # Load models and build the index before timing requests.
            index.ask("freedom of speech", mode, rerank)
            records = []
            for row in rows:
                start = perf_counter()
                result = index.ask(row["question"], mode, rerank)
                ms = (perf_counter() - start) * 1000
                record = score(row, result, docs)
                record.update(ms=ms, configuration=tag, question=row["question"])
                records.append(record)
                if not record["correct_evidence"] or record["exact_support"] is False:
                    failures.append(record)
            (out / (tag + ".json")).write_text(json.dumps(records, indent=2))
            report.append(
                dict(
                    words=size,
                    mode=mode,
                    rerank=rerank,
                    k=cfg["k"],
                    **summarize(records),
                )
            )
            print(tag, flush=True)
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    failures.sort(
        key=lambda r: (
            r["exact_support"] is not False,
            not r["answered"],
            bool(r["rank"]),
            -r["rank"],
        )
    )
    unique = {}
    for r in failures:
        unique.setdefault(r["id"], r)
    (out / "review.json").write_text(json.dumps(list(unique.values())[:10], indent=2))


if __name__ == "__main__":
    main()
