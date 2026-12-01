# IR Project Report - Education version

**Team members:**

| Name | ID |
|---|---|
| Hamza Waleed Mohammed | 212400899 |
| Abdelrahman Samy Zein El Abdein | 212400544 |
| Adham Khairy Ramadan | 212400119 |
| Al Baraa Mohammed Mahmoad | 212400157 |
| Belal Mohammed Ramadan | 212400221 |
| Jana Mostafa Mohammed | 212400263 |

Dataset: 10 documents (`data/d1.txt` ... `data/d10.txt`), 28 distinct terms. Part A is a Spark
(PySpark) application that builds the positional index, Part B reads that index and does the
retrieval and ranking. The screenshots are taken from the web UI of the project; the same
tables are saved as text in `outputs/`.

## 1. System architecture and implementation

The project runs as a single Docker container that holds Spark, Python and the web UI, so it
runs the same way on any machine. The project folder is mounted into the container, so the
dataset, the code and the outputs are shared with the host.

```
 data/*.txt ──► Part A (PySpark)              ──► outputs/positional_index/ ──► Part B ──► outputs/*.txt
                src/positional_index.py            (term, doc, positions)        src/retrieval.py   (tables)
                                                                                      │
                                                                                      ▼
                                                                             src/app.py (Streamlit UI)
```

- **Part A - `src/positional_index.py`** is the PySpark application. It reads the document
  folder, tokenizes and numbers the words, and groups the positions by term and document to
  produce the positional index.
- **Part B - `src/retrieval.py`** reads that index and computes TF, DF, IDF, weighted TF,
  TF-IDF, document vector lengths and the normalized matrix, then answers phrase and Boolean
  queries and ranks the matching documents by cosine similarity.
- **UI - `src/app.py`** is a Streamlit interface over the same Part B functions: a search box,
  a tab per table, and a sidebar to import a different dataset folder (see section 5).

**Role of PySpark.** Spark does the reading, tokenizing and index construction in Part A. It
reads every file as one record (`wholeTextFiles`), emits `((term, doc), position)` pairs
(`flatMap`), groups the positions per `(term, doc)` and then per term (`groupByKey`), and
sorts the terms (`sortByKey`). With 10 files this is instant, but the same code scales to
millions of files across a cluster without change.

### Implementation

Part A builds the index in one Spark chain and saves it as text:

```python
index = (sc.wholeTextFiles(DATA_DIR + "/*.txt")          # (path, text) per file
         .flatMap(words_with_positions)                  # ((term, doc), position)
         .groupByKey()                                   # (term, doc) -> positions
         .map(lambda x: (x[0][0], (x[0][1], sorted(x[1]))))
         .groupByKey()                                   # term -> its (doc, positions)
         .mapValues(lambda docs: sorted(docs, key=lambda d: natural_key(d[0])))
         .sortByKey().collect())                         # terms in a-z order
```

Each saved line is `term <TAB> doc:pos,pos;doc:pos` (e.g. `online<TAB>d1:1;d5:1,5,8`).

Part B (`src/retrieval.py`) implements the rest with pandas:

- `load_index()` parses the text index into `{term: {doc: [positions]}}`.
- `build_matrices()` builds the TF table, then DF, IDF, weighted TF, TF-IDF, the per-document
  vector lengths and the normalized matrix. `N` is the number of documents found in the
  index, not a constant.
- `phrase_match()` returns the documents where the query words occur at consecutive positions
  (word *i* at position *p + i*).
- `run_query()` splits on `AND` / `AND NOT`, weights the query like a document, and scores each
  matching document by the cosine (dot product of the two normalized vectors).

The UI (`src/app.py`) calls these same functions and adds the dataset-import sidebar. Document
names are ordered with a natural-sort key so `d2` comes before `d10` and plain names such as
`soup` or `bread` sort alphabetically, so no filename pattern is assumed.

## 2. Execution instructions

Only Docker is required. From the project folder:

```bash
docker compose build                                             # once
docker compose run --rm app spark-submit src/positional_index.py # Part A: build the index
docker compose run --rm app python3 src/retrieval.py             # Part B: tables + queries
docker compose up -d                                             # UI at http://localhost:8501
docker compose down                                              # stop the UI
```

Every table is printed in the terminal and saved under `outputs/`. To index a different
folder from the command line, pass it as an argument, e.g.
`spark-submit src/positional_index.py my_dataset`.

## 3. Sample outputs and results

### Dataset

![The 10 documents](screenshots/12_documents.png)

### Part A - Positional index (Spark)

The index is built by `src/positional_index.py`, run with `spark-submit` inside the Docker
container. Spark reads each file, numbers its words starting from 1, and groups the positions
by term and document.

Each term with the documents that contain it and all its positions (positions start at 1):

![Positional index](screenshots/02_positional_index.png)

### Part B - Term frequency (TF)

![Raw TF for every term in every document](screenshots/03_tf.png)

Weighted TF = 1 + log10(TF), and 0 when the term is not in the document:

![Weighted TF](screenshots/05_weighted_tf.png)

### Part B - DF and IDF

IDF = log10(10 / DF).

![DF and IDF for every term](screenshots/04_df_idf.png)

### Part B - TF-IDF matrix

TF-IDF = weighted TF x IDF.

![TF-IDF matrix](screenshots/06_tf_idf.png)

### Part B - Document vector lengths and normalized TF-IDF

The first row is the length of each document vector, the table below is TF-IDF divided by
that length.

![Document vector lengths and normalized TF-IDF matrix](screenshots/07_normalized_tf_idf.png)

### Part B - Phrase query "online learning"

Matching documents with start positions and token ranges, the query vector, and the matching
documents ranked by similarity.

![Phrase query "online learning"](screenshots/08_query_online_learning.png)

### Part B - Phrase query "student assessment"

![Phrase query "student assessment"](screenshots/09_query_student_assessment.png)

### Part B - Boolean query "online learning AND student assessment"

Only d5 contains both phrases.

![Boolean AND query](screenshots/10_query_and.png)

### Part B - Boolean query "online learning AND NOT student assessment"

d5 is removed because it contains the second phrase.

![Boolean AND NOT query](screenshots/11_query_and_not.png)

### Summary of the query results

| Query | Matching documents | Ranking |
|---|---|---|
| online learning | d1, d2, d5, d9 | d1 (1.0000) > d5 (0.4476) > d2 (0.4226) > d9 (0.1939) |
| student assessment | d3, d5, d8 | d3 (0.4226) > d5 (0.3051) > d8 (0.2731) |
| online learning AND student assessment | d5 | d5 (0.5322) |
| online learning AND NOT student assessment | d1, d2, d9 | d1 (1.0000) > d2 (0.4226) > d9 (0.1939) |

## 4. Algorithms and formulas

| Quantity | Formula |
|---|---|
| Term frequency | TF(t, d) = number of positions of t in d |
| Weighted TF | 1 + log10(TF) if TF > 0, else 0 |
| Document frequency | DF(t) = number of documents containing t |
| Inverse document frequency | IDF(t) = log10(N / DF(t)), N = number of documents |
| TF-IDF | weighted TF x IDF |
| Document vector length | length(d) = sqrt( sum over t of TF-IDF(t, d)^2 ) |
| Normalized weight | TF-IDF(t, d) / length(d) |
| Phrase match | term i at position p + i for every i (consecutive positions) |
| Similarity (cosine) | score(q, d) = sum over t of normalized_q(t) x normalized_d(t) |

### Positional information and phrase queries

The index stores every position of a term in every document:

```
online      d1: 1; d2: 1; d5: 1, 5, 8; d9: 1
learning    d1: 2; d2: 2; d3: 5; d4: 7; d5: 2, 9; d7: 7; d9: 2, 6; d10: 8
student     d2: 4; d3: 1; d4: 4; d5: 3; d7: 4; d8: 1, 3; d9: 5; d10: 5
assessment  d3: 2; d5: 4; d8: 2, 4; d10: 9
```

A phrase matches when its words are next to each other, so for "online learning" we need
`online` at position p and `learning` at p+1. In d5, `online` is at 1, 5, 8 and `learning`
at 2, 9, which gives two matches (tokens 1-2 and 8-9). Position 5 does not count because
token 6 is `courses`.

d10 shows why positions are needed. It contains both `student` (5) and `assessment` (9), but
not next to each other, so it does not match "student assessment". An index without positions
could not tell d10 apart from d3, d5 and d8.

### DF, IDF and repeated terms

DF is the number of documents that contain the term, and IDF = log10(N / DF). They move in
opposite directions: a term found in many documents gets a low IDF because it does not help to
separate documents.

| Term | DF | IDF |
|---|---|---|
| learning, student | 8 | 0.0969 |
| online, assessment | 4 | 0.3979 |
| courses, research | 1 | 1.0000 |

TF counts occurrences inside one document, so repeating a term raises it. `online` appears
3 times in d5 (TF = 3) and once in d1 (TF = 1). We use 1 + log10(TF) so that 3 occurrences
count more than 1, but not 3 times more: 1.4771 against 1.0000. Repetition does not change DF:
`online` occurs 6 times in total but only in 4 documents.

### TF-IDF and normalization

TF-IDF multiplies the two, so a term gets a high weight when it is frequent in the document
and rare in the collection. In d1 ("online learning") both words occur once, but `online` gets
0.3979 and `learning` only 0.0969, because `learning` is in 8 of the 10 documents.

Long documents have more terms and so longer vectors (d1: 0.4096, d9: 2.1483). Dividing by
the vector length removes this advantage. For "online learning", the dot product without
normalization would be 0.2461 for d5 and 0.1677 for d1, putting d5 first. After normalization
d1 gets 1.0000 and d5 0.4476, which makes more sense: d1 is exactly the query, while most of
d5 is about other things.

### Similarity and ranking

The query is weighted like a document (weighted TF x IDF) and normalized. The score of a
document is the dot product of the two normalized vectors, which is the cosine of the angle
between them. Matching documents are sorted from highest to lowest score.

For "online learning" the normalized query weights are online = 0.9716 and learning = 0.2366:

| Doc | Calculation | Score |
|---|---|---|
| d1 | 0.9716 x 0.9716 + 0.2366 x 0.2366 | 1.0000 |
| d5 | 0.9716 x 0.4378 + 0.2366 x 0.0939 | 0.4476 |
| d2 | 0.9716 x 0.4106 + 0.2366 x 0.1000 | 0.4226 |
| d9 | 0.9716 x 0.1852 + 0.2366 x 0.0587 | 0.1939 |

Ranking: d1 > d5 > d2 > d9. d5 beats d2 because it repeats `online` three times. d9 is last
because it is long and most of its weight is on rare words like `platforms` and `digital`.

For "student assessment" the ranking is d3 (0.4226) > d5 (0.3051) > d8 (0.2731). d8 contains
the phrase twice but is still last, for the same reason as d9.

### AND vs AND NOT

"online learning" matches {d1, d2, d5, d9} and "student assessment" matches {d3, d5, d8}.

- `online learning AND student assessment` keeps the documents in both sets: only d5
  (score 0.5322). The query vector uses all four terms, length 0.579220.
- `online learning AND NOT student assessment` keeps the documents of the first set that are
  not in the second: d1, d2, d9. d5 is dropped because it contains "student assessment" at
  tokens 3-4. The second phrase only filters, so the query vector uses just `online` and
  `learning` (length 0.409570) and the ranking is d1 (1.0000) > d2 (0.4226) > d9 (0.1939).

AND is symmetric, AND NOT is not: swapping the phrases would give {d3, d8}.

## 5. Dataset flexibility (bonus)

Nothing in the pipeline is tied to this dataset. Part A accepts any folder of `.txt` files with
any names and any number of documents; the document count `N` used in `IDF = log10(N / DF)` is
read from the data, and the query results are always computed from the imported folder, never
hardcoded. The web UI has a **Dataset** sidebar: type a folder of `.txt` files, press *Build
positional index with Spark*, and the UI re-runs Part A on that folder and reloads every table.
The example-query buttons are generated from the loaded dataset (its most frequent real
phrases), so they adapt to each domain.

As a check, the same code was run unchanged on a small **cooking** dataset with different file
names (`soup.txt`, `bread.txt`, `salad.txt`, `pasta.txt`, `cake.txt`, `juice.txt`, so N = 6):

| Query | Matching documents | Ranking |
|---|---|---|
| fresh tomato | soup, pasta, salad | soup (0.399) > pasta (0.291) > salad (0.225) |
| fresh garlic | bread, pasta | bread (0.558) > pasta (0.446) |
| fresh tomato AND fresh garlic | pasta | pasta (0.525) |
| fresh tomato AND NOT fresh garlic | soup, salad | soup (0.399) > salad (0.225) |

The positional index, TF/DF/IDF, TF-IDF, normalization and ranking were all produced for this
new domain with no code change, which demonstrates the dataset-flexibility bonus.

## 6. Rubric coverage

| # | Requirement | Where it is met |
|---|---|---|
| 1 | Spark application | `src/positional_index.py` (PySpark), section 1 |
| 2 | Dataset import (.txt folder) | `wholeTextFiles` in Part A; UI sidebar import, section 5 |
| 3 | Positional index (term, doc IDs, positions) | section 3, positional index figure |
| 4 | Query processing (term, phrase, AND, AND NOT) | section 3 queries, section 4 formulas |
| 5 | TF, DF, IDF | section 3 TF and DF/IDF figures |
| 6 | TF-IDF and normalization (+ vector lengths) | section 3 TF-IDF and normalized figures |
| 7 | Similarity and ranking (high to low) | section 3 summary table, section 4 similarity |
| 8 | Clear results presentation | all figures in section 3, saved in `outputs/` |
| Bonus | GUI | `src/app.py` (Streamlit), sections 1-2 |
| Bonus | Dataset flexibility | section 5 |
