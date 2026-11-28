"""Compare our results with the reference tables of the project PDF (Education version).

reference/education_expected.json holds the PDF values. Numbers have to agree
to 4 decimal places (6 for the query vector lengths).

    python3 src/verify_reference.py
"""
import json
import os
import sys

import numpy as np

from retrieval import (QUERIES, ROOT, build_matrices, load_index, phrase_match,
                       run_query, token_ranges)

failed = []


def check(name, ok):
    print(("ok    " if ok else "FAIL  ") + name)
    if not ok:
        failed.append(name)


def close(got, want, places=4):
    got, want = np.asarray(got, float), np.asarray(want, float)
    return got.shape == want.shape and bool(
        np.all(np.abs(got - want) <= 0.5 * 10 ** -places + 1e-9))


with open(os.path.join(ROOT, "reference", "education_expected.json")) as f:
    ref = json.load(f)

index = load_index()
tf, df, idf, wtf, tfidf, lengths, norm = build_matrices(index)
terms = list(ref["positional_index"])

texts = {}
for doc in ref["dataset"]:
    with open(os.path.join(ROOT, doc + ".txt")) as f:
        texts[doc] = " ".join(f.read().lower().split())
check("dataset", texts == ref["dataset"])
check("positional index", index == ref["positional_index"] and list(index) == terms)

for name, frame, key in [("raw TF", tf, "raw_tf"), ("weighted TF", wtf, "weighted_tf"),
                         ("TF-IDF", tfidf, "tf_idf"),
                         ("normalized TF-IDF", norm, "normalized_tf_idf")]:
    check(name, list(frame.index) == terms and close(frame, list(ref[key].values())))

check("DF", df.to_dict() == ref["df"])
check("IDF", close(idf, list(ref["idf"].values())))
check("document vector lengths", lengths.index.tolist() == list(ref["doc_vector_lengths"])
      and close(lengths, list(ref["doc_vector_lengths"].values())))

for query in QUERIES:
    want = ref["queries"][query]
    docs, q, length, scores = run_query(query, index, idf, norm)
    ranking = scores.sort_values(ascending=False, kind="stable").index.tolist()

    if "phrase_matches" in want:
        got = {doc: {"starts": s, "ranges": token_ranges(s, len(query.split()))}
               for doc, s in phrase_match(index, query).items()}
        check(f'"{query}" phrase matches', got == want["phrase_matches"])

    check(f'"{query}" matching documents', docs == want["matched_docs"])
    check(f'"{query}" query vector length', close(length, want["query_vector_length"], 6))
    check(f'"{query}" query vector', list(q.index) == list(want["query_vector"]) and close(
        q, [[v["weighted_tf"], v["tf_idf"], v["normalized"]]
            for v in want["query_vector"].values()]))
    check(f'"{query}" similarity', close(scores, list(want["similarity"].values())))
    check(f'"{query}" ranking', ranking == want["ranking"])

print("\n" + (f"{len(failed)} check(s) FAILED" if failed
              else "All outputs match the PDF reference values."))
sys.exit(1 if failed else 0)
