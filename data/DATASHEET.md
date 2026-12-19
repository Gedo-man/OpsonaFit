# Datasheet

## Knowledge base: `raw/chapters.jsonl`

| | |
|---|---|
| Source | *Nutrition: Science and Everyday Application*, 2nd edition, Open Washington Pressbooks ([link](https://openwa.pressbooks.pub/nutritionscience2e0630/)) |
| License | CC BY-NC 4.0. Non-commercial use with attribution. Every answer in the app links to the source and its license. |
| Size | 34 chapters, about 73,000 words |
| Format | One JSON object per line: `id`, `title`, `url` (chapter URL when recorded, else empty), `text` (whitespace-normalised plain text) |
| Collected | 2026. The chapter text was taken from the book's web pages. Navigation, figures and tables were dropped. Table contents appear only where the page rendered them as text. |

**How this snapshot was made.** Two earlier crawls each stored the book as overlapping fixed-size fragments: 5 chapters as 900-character fragments, and 29 chapters as about 2,400-character fragments. For each chapter, the fragments were stitched back together by removing the exact text overlap between consecutive fragments. Every pair overlapped by at least 30 identical characters, so no text was lost or duplicated. The site now blocks automated downloads, so this file is the frozen, canonical copy of the corpus.

**Passages.** The app never stores passages. It cuts them from this file at start-up with one deterministic chunker (`src/opsonafit/corpus.py`). The chunker packs whole sentences into passages of up to 900 characters, and neighbouring passages share one sentence. With the defaults this gives 678 passages, with a median length of 828 characters. A fingerprint of the passages and the embedding model decides whether a saved search index can be reused.

## Test set: `eval/questions.jsonl`

| | |
|---|---|
| Size | 49 questions |
| Fields | `id`, `question`, `answer` (a short span copied verbatim from the book), `chapter` |
| Written by | The project author, by hand, while reading the chapters |
| Relevance | A retrieved passage counts as relevant when it contains the `answer` text, after lower-casing and collapsing whitespace. Judging by text rather than passage id keeps the labels valid under any chunking. |

**Known limits.**
- All 49 questions come from **5 of the 34 chapters**: nutrition and health, classes of nutrients, protein, exercise fuel, and athletes' needs. Results describe those chapters only.
- One author wrote both the questions and the answer spans, so the questions may echo the book's wording more closely than real users would.
- A small set gives wide confidence intervals. Every result in `results/` reports a 95% bootstrap interval.
