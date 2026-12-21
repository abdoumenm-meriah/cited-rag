import importlib.util

import numpy as np
import pytest

from evaluate import load_questions, score, summarize
from rag import Search, chunks, config, fuse, supported


def docs():
    texts = [
        "The blue crate holds four pencils.",
        "A green basket sits in a room.",
        "A silver clock marks the hour.",
        "Glass breaks easily on stone.",
        "Water runs downhill after rain.",
    ]
    return {
        str(i): dict(id=str(i), url="https://example.org/" + str(i), text=t)
        for i, t in enumerate(texts)
    }


class MockModel:
    def embed(self, texts):
        return np.array(
            [[1.0, 0.0] if "crate" in t else [0.0, 1.0] for t in texts], dtype="float32"
        )

    def logits(self, pairs):
        return [3 if "crate" in p else -3 for _, p in pairs]


def test_retrieval():
    d = docs()
    search = Search(d, config(), MockModel())
    result = search.ask("blue crate", "bm25")
    assert supported(result, d)
    assert search.ask("satellite orbit", "bm25")["citation"] is None
    assert search.ask("green basket", "bm25")["citation"] is None
    result["answer"] = "changed"
    assert not supported(result, d)


@pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason="FAISS required")
def test_vector_index():
    d = docs()
    for mode in ("dense", "hybrid"):
        assert supported(Search(d, config(), MockModel()).ask("blue crate", mode), d)


def test_overlap_and_rank():
    d = docs()
    d["0"]["text"] = " ".join(str(i) for i in range(31))
    for p in chunks(d, 8):
        assert p["text"] == d[p["id"]]["text"][p["start"] : p["end"]]
    assert fuse([[0, 1], [1, 2]])[0] == 1


def test_scores_and_template(tmp_path):
    d = docs()
    result = Search(d, config(), MockModel()).ask("blue crate", "bm25")
    row = dict(
        id="a", kind="direct", source_id="0", passage="four pencils", answer="four"
    )
    r = score(row, result, d)
    assert summarize([dict(r, ms=1)])["mrr_at_k"] == 1
    assert score(dict(row, kind="unanswerable"), result, d)["correct_evidence"] is False
    file = tmp_path / "empty.csv"
    file.write_text("id,question,split\na,,test\n")
    with pytest.raises(ValueError):
        load_questions(file, d, "test")


def test_bad_picker(monkeypatch):
    import rag

    monkeypatch.setattr(rag, "select", lambda *a: 999)
    result = Search(docs(), {**config(), "ollama": "mock"}, MockModel()).ask(
        "blue crate", "bm25"
    )
    assert result["citation"] is None
