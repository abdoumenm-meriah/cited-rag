# cited-rag

Ask a question about the US Constitution and its amendments. The program returns a passage with its source URL, paragraph ID and character range, or says it couldn't find enough evidence. You can compare which part of the search helped find the right text.

## Quickstart

Use a Python 3.12 virtual environment on Linux. Installation and the first search download packages and model weights. Allow several GB of disk space. Install a CPU build of PyTorch first if you want to avoid GPU packages.

```bash
python -m pip install -r requirements.txt
python prepare.py
python rag.py "What protects freedom of speech?"
```

For a quick keyword-only check run `python rag.py --lexical "What protects freedom of speech?"`. The output should point to bill-of-rights-transcript-023. Offsets start at zero and exclude the end position. They refer to whitespace-normalized paragraphs in data/corpus.jsonl.

```mermaid
flowchart LR
  Archives --> Paragraphs --> Windows
  Windows --> BM25
  Windows --> FAISS
  BM25 --> Fusion
  FAISS --> Fusion
  Fusion --> Reranker --> Gate
  Gate --> Refusal
  Gate --> Quote[Exact passage and URL]
  Gate --> Picker[Optional local LLM] --> Quote
  Picker --> Refusal
```

## Corpus and models

The downloader selects historic public-domain US constitutional text from the National Archives [Constitution](https://www.archives.gov/founding-docs/constitution-transcript), [Bill of Rights](https://www.archives.gov/founding-docs/bill-of-rights-transcript) and [later amendments](https://www.archives.gov/founding-docs/amendments-11-27). Check the [Archives guidance](https://www.archives.gov/faqs) and license of each source before reuse. This repository distributes the downloader. It stops if paragraph counts change.

The default uses [MiniLM embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [FAISS](https://github.com/facebookresearch/faiss), [rank-bm25](https://github.com/dorianbrown/rank_bm25) and a [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). Check the model cards before downloading. Reciprocal rank fusion follows Cormack, Clarke and Buettcher (2009). The citation checks and evaluation harness are specific to this project.

To try a local model, run Ollama locally, pull a model you have permission to use and set the ollama field in config.json to its installed tag. Leaving it empty uses the highest eligible quote. The model can select a passage or decline. It cannot rewrite the passage. No question is sent to a hosted language model.

## Evaluation

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
cp questions.csv data/questions.csv
```

Follow [the annotation guide](docs/evaluation.md) before running the next commands. Write your own questions, answers and evidence. The evaluator rejects blank rows in the selected split. Use a separate copy of the output folder for each set of thresholds.

```bash
python evaluate.py --questions data/questions.csv --split dev
python evaluate.py --questions data/questions.csv --split test
```

## Results

Fill each cell as **Recall@5 / MRR@5 / gold evidence / correct refusal** from results/test/metrics.csv. The twelve configurations share the same questions.

| Words | Retrieval | Without reranking | With reranking |
|---|---|---|---|
| 48 | BM25 | TBD | TBD |
| 48 | Dense | TBD | TBD |
| 48 | Hybrid | TBD | TBD |
| 96 | BM25 | TBD | TBD |
| 96 | Dense | TBD | TBD |
| 96 | Hybrid | TBD | TBD |

| Chosen configuration | Quote faithfulness | Human relevance | p50 ms | p95 ms | Cost per 100 queries |
|---|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD | TBD |

Record the processor, model revisions, number of refusals and cost assumptions. Local execution uses compute even when there is no API invoice.

## When this fails

A passage can contain all the query terms and still answer a different question. The overlap gate can reject good paraphrases and the reranker can favor a related clause. Thresholds are uncalibrated starting values. A question requiring multiple clauses may receive incomplete evidence. The documents include superseded text. Use this for studying retrieval, not as a source of current legal advice.

See [design notes and review questions](docs/review.md). Code is available under the [MIT license](LICENSE).

## Scholarship acknowledgment

My master’s studies in Computer Science at Université Sorbonne Paris Nord are supported by an excellence scholarship from the [EUR Paris Nord Graduate School in Mathematics and Computer Science](https://eur.univ-paris13.fr/) (PNGS-M&CS). The French government supports the programme under [ANR-18-EURE-0024](https://anr.fr/ProjetIA-18-EURE-0024).
