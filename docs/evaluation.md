# Write the benchmark before tuning

Make a local copy of questions.csv under data/. Its 60 empty rows reserve ten development cases and fifty test cases. The category labels are prompts for authors. No questions or ground truths have been supplied.

1. Save the corpus SHA256 from prepare.py. Open data/corpus.jsonl in a text editor. Read the original documents first. Verify the transcript, URL and reuse rights.
2. Write direct questions by hand across all three documents. For a paraphrase use different wording, and for a similar-clause question make sure a nearby clause would give a different answer. Avoid questions that need outside law or a ruling on present-day validity.
3. Put your short answer in answer. Copy the paragraph id into source_id and the smallest complete verbatim evidence into passage, ideally under 24 words. Avoid evidence that occurs in more than one place. The loader checks exact text. Use a CSV editor to preserve commas and quotes.
4. For unanswerable rows write plausible questions whose answers are missing across the entire corpus. Leave answer, source_id and passage empty. Ask a second reader to check your labels. Keep close paraphrases and the same underlying fact in one split only.
5. Freeze the held-out rows. On dev only, choose thresholds and record the reason. Run the test once with those choices. If you tune on the test errors, collect a fresh test set before claiming improvement.

## Metrics

Recall@k is the fraction of answerable questions whose exact gold passage fits in one of the first k chunks from the right paragraph. MRR@k averages reciprocal first-hit ranks, with a miss worth zero. A chunk boundary can cause a miss even for the right paragraph.

Quote faithfulness checks URL, paragraph, offsets and exact equality for answered queries. It measures copying accuracy only. Gold evidence measures whether the selected quote contains the annotated passage for answerable questions. Correct refusal uses the unanswerable subset. A system that refuses everything earns no gold-evidence credit. Inspect paraphrases manually because alternative valid evidence may score as a miss.

Read results/test/review.json. It prioritizes broken citations, wrong accepted answers and missing evidence, keeping up to ten distinct question IDs. Use errors.csv to record the cause, proposed change and recheck. Mark each accepted quote as fully answering, partially answering or irrelevant and record the count of fully answering quotes divided by reviewed quotes. List the sampling method. A review of worst cases alone cannot estimate overall quality.

## Reproducibility

Save the output of python -m pip freeze, CPU, thread count, both Hugging Face model revisions, config, local LLM tag, SHA256 values and the raw per-query JSON. The corpus and model host may change. Timings use a warmup query and exclude index creation and model downloads. Measure wall time and electricity separately if reporting local cost. No hosted generation API is called.
