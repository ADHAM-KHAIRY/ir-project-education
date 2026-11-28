# IR Project - Education version

A small search engine over 10 short documents (`data/d1.txt` ... `data/d10.txt`).

- **Part A** (`src/positional_index.py`): Spark builds a positional index.
- **Part B** (`src/retrieval.py`): TF, IDF, TF-IDF, phrase queries, AND / AND NOT, ranking.
- **UI** (`src/app.py`): the same thing in the browser.
- `REPORT.md` / `REPORT.pdf`: results with screenshots and the Part C answers.

## Run it

You only need Docker.

```bash
docker compose build                                         # once
docker compose run --rm app spark-submit src/positional_index.py   # Part A
docker compose run --rm app python3 src/retrieval.py               # Part B
docker compose up -d                                         # UI at http://localhost:8501
docker compose down                                          # stop
```

Every table is printed in the terminal and saved in `outputs/`.

## How it works, explained simply

### The problem

We have 10 documents. Someone types a few words. We must find the documents that contain
those words **as a phrase** and put the best one first.

### Step 1: the positional index (Part A)

It is like the index at the back of a book, but for every word it also remembers
**which word number** it is in each document.

d5 is: `online learning student assessment online courses support online learning`

```
word 1 = online, word 2 = learning, word 3 = student, ...
```

So the index says:

```
online     d1: 1; d2: 1; d5: 1, 5, 8; d9: 1
learning   d1: 2; d2: 2; d3: 5; d4: 7; d5: 2, 9; ...
```

Read it as: "online is in d5 at word 1, word 5 and word 8".

Spark does this in 3 moves: read each file, cut it into words and number them, then group
the numbers by word and by document.

### Step 2: how important is a word? (Part B)

Three numbers, all computed from the index:

| Name | Question it answers | Example |
|---|---|---|
| **TF** | How many times is the word in this document? | `online` in d5 = 3 |
| **DF** | In how many documents is the word? | `learning` = 8, `courses` = 1 |
| **IDF** = log10(10 / DF) | Is the word rare? Rare = big number | `learning` = 0.0969, `courses` = 1.0 |

Why IDF: `learning` is in almost every document, so it tells us nothing. `courses` is in only
one document, so it tells us a lot.

Two small adjustments:

- **Weighted TF** = 1 + log10(TF). A word that appears 3 times is more important than once,
  but not 3 times more: 3 becomes 1.4771.
- **TF-IDF** = weighted TF x IDF. Big when the word is frequent in this document **and** rare
  in the others. This is the final weight of a word in a document.

### Step 3: normalization

A long document has more words, so it collects more weight just for being long. To be fair we
divide every weight in a document by the "length" of that document (square root of the sum of
the squared weights). After that every document has length 1.

### Step 4: phrase queries

"online learning" matches a document only if `learning` comes **right after** `online`:
`online` at word p and `learning` at word p + 1. This is why we stored positions.

- d5: `online` at 1, 5, 8 and `learning` at 2, 9 → matches at 1 and at 8.
- d10 has `student` at 5 and `assessment` at 9. Both words are there but not next to each
  other, so "student assessment" does **not** match d10.

### Step 5: scoring and ranking

The query is treated like a tiny document: same weights, also normalized. Then for each
matching document:

```
score = (query weight of word 1 x document weight of word 1) + (same for word 2) + ...
```

This is the cosine similarity. 1.0 means "the document is exactly the query", closer to 0
means "the document is mostly about other things". Highest score first.

"online learning" gives d1 (1.0000) > d5 (0.4476) > d2 (0.4226) > d9 (0.1939). d1 is first
because d1 is literally "online learning" and nothing else.

### Step 6: AND and AND NOT

First run each phrase alone:

- "online learning" → d1, d2, d5, d9
- "student assessment" → d3, d5, d8

Then:

- **AND** keeps the documents that are in both lists → d5.
- **AND NOT** keeps the documents of the first list that are not in the second → d1, d2, d9.

### Where is this in the code?

| What | Where |
|---|---|
| Cut files into numbered words, group them | `src/positional_index.py` (the whole file) |
| Read the index back | `load_index()` in `src/retrieval.py` |
| TF, DF, IDF, TF-IDF, lengths, normalization | `build_matrices()` |
| Phrase matching with positions | `phrase_match()` |
| AND / AND NOT, query weights, scores | `run_query()` |
| Printing and saving the tables | bottom of `src/retrieval.py` |

### If someone asks

- **Why Spark?** The assignment asks for it. With 10 files it is not needed, but the same code
  would work on millions of files.
- **Why positions?** Without them we cannot tell "student assessment" from a document that
  has both words far apart (d10).
- **Why log?** So repeating a word 100 times does not make a document 100 times better.
- **Why normalize?** So long documents do not win just because they are long.
- **Why is d8 last for "student assessment" although it has the phrase twice?** It is a long
  document about other things too (research, data, analysis), so the phrase is a small part
  of it.
