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

## Knowledge base: `raw/human_nutrition.jsonl`

| | |
|---|---|
| Source | *Human Nutrition: 2020 Edition*, University of Hawai‘i at Mānoa Food Science and Human Nutrition Program ([link](https://pressbooks.oer.hawaii.edu/humannutrition2/)) |
| License | Set per section by the publisher: 114 sections CC BY-NC-SA 4.0, 15 sections CC BY 4.0. Each row records its own license, and every answer links to it. As the ShareAlike terms require, this file is shared under the same license as its sections. |
| Size | 129 sections from 18 chapters, about 167,000 words. The appendices (reference tables) are left out. |
| Format | As above, plus `chapter` (the book chapter the section belongs to), `source_title`, `source_url`, `license`, `license_url` |
| Collected | 25 December 2026 with `scripts/fetch_human_nutrition.py`, which reads the book's Pressbooks JSON API. Figures, captions, footnote marks, glossary pop-ups, end-of-section exercises and the References list of each section were dropped. Tables are kept as `cell | cell` lines. |

**Passages.** The app never stores passages. It cuts them from these files at start-up with one deterministic chunker (`src/opsonafit/corpus.py`). The chunker packs whole sentences into passages of up to 900 characters, and neighbouring passages share one sentence. With the defaults the two books give 2,186 passages (678 from the first book). A fingerprint of the passages and the embedding model decides whether a saved search index can be reused.

## Test set: `eval/questions.jsonl`

| | |
|---|---|
| Size | 96 questions: 49 original, plus one for each of the other 29 chapters of the first book and one for each of the 18 chapters of the second |
| Fields | `id`, `question`, `answer` (a short span copied verbatim from a book), `chapter`, `source` (the book), optional `alt_answers` (the same fact as worded in the other book) |
| Written by | g04–g52: the project author, by hand, while reading the chapters. g053–g099 and the `alt_answers`: added on 25 December 2026 from candidate sentences picked by script from each chapter; not yet reviewed by the author. |
| Relevance | A retrieved passage counts as relevant when it contains the `answer` text or one of the `alt_answers`, after lower-casing and collapsing whitespace. Judging by text rather than passage id keeps the labels valid under any chunking. A test checks that every span is in the corpus and every chapter has a question. |

**Known limits.**
- Every chapter now has at least one question, but most chapters have only one, so per-chapter results are not meaningful.
- The questions were written with the answer span in view, so they may echo the books' wording more closely than real users would.
- Some original questions refer to the first book itself ("this section", "the textbook", figure credits). With a second book in the index they are harder to find and count as misses.
- A small set gives wide confidence intervals. Every result in `results/` reports a 95% bootstrap interval.
