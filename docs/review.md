# Design review

## 1. Why return a passage?

A quote has a checkable origin. A generated explanation could add unsupported claims, so the optional model only selects an index.

## 2. Why fuse ranks?

BM25 and cosine scores use different scales. Summing reciprocal ranks lets a passage gain credit for appearing in both lists.

## 3. How does chunk size affect recall?

Shorter windows can split evidence. Longer ones retain context but can bury the specific clause inside unrelated text.

## 4. Why measure refusal separately?

A selective system can raise precision by answering fewer questions. Reporting refusal and evidence coverage together exposes that tradeoff.

## 5. What does a correct citation prove?

The text occurs at the stated location. Only a separate relevance check can tell whether it answers the question.

## Suggested commit order

1. Download and normalize three official transcripts
2. Build BM25 and FAISS passage search
3. Rerank and constrain answer selection
4. Score retrieval, refusals and citations
5. Add the annotation worksheet and review process
