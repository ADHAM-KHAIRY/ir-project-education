# IR Project Report - Education version

**Team members:** (add names and IDs here)

Dataset: 10 documents (`d1.txt` ... `d10.txt`), 28 distinct terms. Part A is a Spark (PySpark)
application that builds the positional index, Part B reads that index and does the retrieval
and ranking. The screenshots below are taken from the running system (Spark master page and
the web UI of the project); the same tables are saved as text in `outputs/`.

## 1. Results

### Dataset

![The 10 documents](screenshots/12_documents.png)

### Part A - Positional index (Spark)

The index is built by `src/positional_index.py`, submitted with `spark-submit` to a Spark
standalone cluster (1 master, 1 worker) running in Docker. The master page shows the worker
and the finished `PositionalIndex` application.

![Spark master: worker alive, PositionalIndex application finished](screenshots/01_spark_master.png)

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

## 2. Explanations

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
