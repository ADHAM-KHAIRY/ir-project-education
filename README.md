# IR Project - Education version

Positional index built with Spark (PySpark), then TF-IDF ranking, phrase queries and
Boolean queries on the 10 Education documents (`d1.txt` ... `d10.txt`).

Everything runs in Docker, only Docker and the Compose plugin are needed.

## Files

- `src/positional_index.py` - Part A, the Spark app
- `src/retrieval.py` - Part B, reads the index from Part A
- `src/verify_reference.py` - compares our results with the reference tables in the PDF
- `src/app.py` - web UI (Streamlit) on top of Part B
- `reference/education_expected.json` - the PDF reference values (Education section)
- `Dockerfile`, `docker-compose.yml` - Spark 3.5.9, 1 master + 1 worker, plus the UI container
- `REPORT.md`, `REPORT.pdf` - report: results with screenshots, then the Part C answers
- `make_pdf.py` - rebuilds `REPORT.pdf` from `REPORT.md` (`python3 make_pdf.py`, needs `markdown` and `weasyprint`)
- `screenshots/` - screenshots of the Spark master page and of every table and query in the UI

## Run

All in one go:

```bash
./run_all.sh
```

Or step by step, from this folder:

```bash
# build and start (1 master + 1 worker), UI at http://localhost:18080
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose build
docker compose up -d

# Part A
docker compose exec spark-master \
  spark-submit --master spark://spark-master:7077 src/positional_index.py

# Part B
docker compose exec spark-master python3 src/retrieval.py

# compare with the PDF
docker compose exec spark-master python3 src/verify_reference.py

# stop
docker compose down
```

The project folder is mounted at `/workspace` in the containers, so `outputs/` shows up
on the host. To remove the image as well: `docker compose down --rmi local`.

The cluster is not really needed for 10 small files. Part A also works in local mode
with a single container:

```bash
docker compose run --rm --no-deps spark-master \
  spark-submit --master "local[*]" src/positional_index.py
```

## Web UI

`docker compose up -d` also starts the UI at <http://localhost:8501> (run Part A first, it
reads the same index). The Search tab takes a phrase or an `AND` / `AND NOT` query and shows
the phrase positions, the query vector and the ranked documents. The other tabs show the
positional index and each matrix.

## Outputs

Each table is printed and also saved in `outputs/`:

| File | Content |
|---|---|
| `positional_index/part-00000` | index written by Spark, one line per term: `online<TAB>d1:1;d2:1;d5:1,5,8;d9:1` |
| `01_positional_index.txt` | the index as a table |
| `02_tf.txt` | raw TF |
| `03_df_idf.txt` | DF and IDF |
| `04_weighted_tf.txt` | 1 + log10(TF) |
| `05_tf_idf.txt` | TF-IDF |
| `06_doc_lengths.txt` | document vector lengths |
| `07_normalized_tf_idf.txt` | normalized TF-IDF |
| `08_phrase_matches.txt` | phrase queries: documents, start positions, token ranges |
| `09_query_ranking.txt` | query vectors, similarities and rankings for the 4 queries |

## Notes

- Tokens are lowercased and split on whitespace, positions start at 1.
- IDF = log10(10 / DF), weighted TF = 1 + log10(TF), TF-IDF = weighted TF x IDF.
- Queries use the same weighting and are normalized, similarity is the dot product with the
  normalized document vector. Only documents that match the query are scored.
- `A AND B` uses the terms of both phrases in the query vector, `A AND NOT B` only the terms of A.
- `AND` / `NOT` must be upper case, lowercase `and` is a normal word in d4, d7 and d8.
- The queries are in the `QUERIES` list at the top of `src/retrieval.py`.
