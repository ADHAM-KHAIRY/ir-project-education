"""Part B: TF, DF/IDF, TF-IDF, phrase queries, Boolean queries and ranking.

Reads the positional index written by Part A (outputs/positional_index/),
prints every table and saves it in outputs/.

    python3 src/retrieval.py
"""
import glob
import math
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

PHRASES = ["online learning", "student assessment"]
QUERIES = PHRASES + [
    "online learning AND student assessment",
    "online learning AND NOT student assessment",
]


def load_index():
    """Part A output -> {term: {doc: [positions]}}"""
    index = {}
    for path in sorted(glob.glob(os.path.join(OUT, "positional_index", "part-*"))):
        with open(path) as f:
            for line in f:
                term, postings = line.rstrip("\n").split("\t")
                index[term] = {}
                for entry in postings.split(";"):
                    doc, positions = entry.split(":")
                    index[term][doc] = [int(p) for p in positions.split(",")]
    if not index:
        sys.exit("No positional index in outputs/positional_index, run Part A first.")
    return index


def build_matrices(index):
    docs = sorted({d for postings in index.values() for d in postings},
                  key=lambda d: int(d[1:]))

    # TF = number of positions of the term in the document
    tf = pd.DataFrame(0, index=sorted(index), columns=docs)
    for term, postings in index.items():
        for doc, positions in postings.items():
            tf.loc[term, doc] = len(positions)

    df = (tf > 0).sum(axis=1)
    idf = np.log10(len(docs) / df)
    wtf = (1 + np.log10(tf.where(tf > 0))).fillna(0)   # 1 + log10(tf), 0 when tf = 0
    tfidf = wtf.mul(idf, axis=0)
    lengths = np.sqrt((tfidf ** 2).sum())              # one length per document
    norm = tfidf / lengths
    return tf, df, idf, wtf, tfidf, lengths, norm


def phrase_match(index, phrase):
    """{doc: [start positions]} where the words of the phrase are consecutive."""
    words = phrase.lower().split()
    if any(w not in index for w in words):
        return {}
    matches = {}
    for doc, starts in index[words[0]].items():
        hits = [p for p in starts
                if all(p + i in index[w].get(doc, []) for i, w in enumerate(words))]
        if hits:
            matches[doc] = hits
    return matches


def token_ranges(starts, n_words):
    return [f"{p}-{p + n_words - 1}" for p in starts]


def run_query(query, index, idf, norm):
    """Returns (matching docs, query vector table, query length, similarity per doc)."""
    if " AND NOT " in query:
        a, b = query.split(" AND NOT ")
        excluded = phrase_match(index, b)
        docs = [d for d in phrase_match(index, a) if d not in excluded]
        words = a.lower().split()          # the excluded phrase is only a filter
    elif " AND " in query:
        a, b = query.split(" AND ")
        second = phrase_match(index, b)
        docs = [d for d in phrase_match(index, a) if d in second]
        words = (a + " " + b).lower().split()
    else:
        docs = list(phrase_match(index, query))
        words = query.lower().split()

    # query vector: same weighting as the documents, with the collection IDF
    counts = Counter(words)
    q = pd.DataFrame(index=list(counts))
    q["weighted TF"] = [1 + math.log10(c) for c in counts.values()]
    q["TF-IDF"] = q["weighted TF"] * idf.reindex(q.index).fillna(0)
    length = math.sqrt((q["TF-IDF"] ** 2).sum())
    q["normalized"] = q["TF-IDF"] / length if length else 0.0

    # dot product with the normalized vectors of the matching docs only
    scores = norm.reindex(q.index).fillna(0)[docs].mul(q["normalized"], axis=0).sum()
    return docs, q, length, scores


def fmt(x):
    return "0" if x == 0 else f"{x:.4f}"


def show(filename, title, text):
    block = f"\n=== {title} ===\n{text}\n"
    print(block)
    with open(os.path.join(OUT, filename), "w") as f:
        f.write(block)


def main():
    index = load_index()
    tf, df, idf, wtf, tfidf, lengths, norm = build_matrices(index)

    show("02_tf.txt", "Term frequency (TF)", tf.to_string())
    show("03_df_idf.txt", f"DF and IDF = log10({tf.shape[1]} / DF)",
         pd.DataFrame({"DF": df, "IDF": idf}).to_string(float_format=fmt))
    show("04_weighted_tf.txt", "Weighted TF = 1 + log10(TF)", wtf.to_string(float_format=fmt))
    show("05_tf_idf.txt", "TF-IDF = weighted TF x IDF", tfidf.to_string(float_format=fmt))
    show("06_doc_lengths.txt", "Document vector lengths",
         lengths.rename("length").to_frame().to_string(float_format=fmt))
    show("07_normalized_tf_idf.txt", "Normalized TF-IDF", norm.to_string(float_format=fmt))

    parts = []
    for phrase in PHRASES:
        matches = phrase_match(index, phrase)
        n = len(phrase.split())
        table = pd.DataFrame({
            "start positions": [", ".join(map(str, s)) for s in matches.values()],
            "token ranges": [", ".join(token_ranges(s, n)) for s in matches.values()],
        }, index=list(matches))
        parts.append(f'"{phrase}"\n{table.to_string()}')
    show("08_phrase_matches.txt", "Phrase queries", "\n\n".join(parts))

    parts = []
    for query in QUERIES:
        docs, q, length, scores = run_query(query, index, idf, norm)
        ranked = scores.sort_values(ascending=False, kind="stable")
        parts.append("\n".join([
            f'Query: "{query}"',
            "Matching documents: " + ", ".join(docs),
            f"Query vector length = {length:.6f}",
            q.to_string(float_format=fmt),
            "",
            scores.rename("similarity").to_frame().to_string(float_format=fmt),
            "Ranking: " + " > ".join(ranked.index),
        ]))
    show("09_query_ranking.txt", "Similarity and ranking", "\n\n".join(parts))


if __name__ == "__main__":
    main()
