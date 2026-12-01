"""Part B - TF, IDF, TF-IDF, phrase queries, Boolean queries and ranking.

Reads the positional index made by Part A (outputs/positional_index/).

Run:  python3 src/retrieval.py
"""
import glob
import math
import re
import sys

import numpy as np
import pandas as pd


def natural_key(name):
    """Sort "d2" before "d10", and plain names like "news" alphabetically."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]

QUERIES = [
    "online learning",
    "student assessment",
    "online learning AND student assessment",
    "online learning AND NOT student assessment",
]


def load_index():
    """Part A output -> {word: {doc: [positions]}}"""
    index = {}
    for path in sorted(glob.glob("outputs/positional_index/part-*")):
        for line in open(path):
            word, postings = line.strip().split("\t")
            index[word] = {}
            for entry in postings.split(";"):                 # "d5:1,5,8"
                doc, positions = entry.split(":")
                index[word][doc] = [int(p) for p in positions.split(",")]
    return index


def build_matrices(index):
    docs = sorted({d for postings in index.values() for d in postings}, key=natural_key)

    # TF = how many times the word is in the document = how many positions it has
    tf = pd.DataFrame(0, index=sorted(index), columns=docs)
    for word, postings in index.items():
        for doc, positions in postings.items():
            tf.loc[word, doc] = len(positions)

    df = (tf > 0).sum(axis=1)                                 # in how many documents
    idf = np.log10(len(docs) / df)
    wtf = (1 + np.log10(tf.where(tf > 0))).fillna(0)          # 1 + log10(TF), 0 if TF = 0
    tfidf = wtf.mul(idf, axis=0)
    lengths = np.sqrt((tfidf ** 2).sum())                     # one length per document
    norm = tfidf / lengths
    return tf, df, idf, wtf, tfidf, lengths, norm


def phrase_match(index, phrase):
    """{doc: [start positions]} where the words of the phrase come one after the other."""
    words = phrase.lower().split()
    if any(w not in index for w in words):
        return {}
    matches = {}
    for doc, starts in index[words[0]].items():
        # the 2nd word must be at start+1, the 3rd at start+2, ...
        hits = [p for p in starts
                if all(p + i in index[w].get(doc, []) for i, w in enumerate(words))]
        if hits:
            matches[doc] = hits
    return matches


def token_ranges(starts, n_words):
    return [f"{p}-{p + n_words - 1}" for p in starts]


def run_query(query, index, idf, norm):
    """Returns (matching docs, query vector, query vector length, score of each doc)."""
    if " AND NOT " in query:
        a, b = query.split(" AND NOT ")
        docs = [d for d in phrase_match(index, a) if d not in phrase_match(index, b)]
        words = a.lower().split()                 # the second phrase only removes docs
    elif " AND " in query:
        a, b = query.split(" AND ")
        docs = [d for d in phrase_match(index, a) if d in phrase_match(index, b)]
        words = (a + " " + b).lower().split()
    else:
        docs = list(phrase_match(index, query))
        words = query.lower().split()

    # the query gets weights the same way a document does
    q = pd.DataFrame(index=list(dict.fromkeys(words)))
    q["weighted TF"] = [1 + math.log10(words.count(w)) for w in q.index]
    q["TF-IDF"] = q["weighted TF"] * idf.reindex(q.index).fillna(0)
    length = math.sqrt((q["TF-IDF"] ** 2).sum())
    q["normalized"] = q["TF-IDF"] / length if length else 0.0

    # score = multiply query weight by document weight for each word, then add up
    scores = norm.reindex(q.index).fillna(0)[docs].mul(q["normalized"], axis=0).sum()
    return docs, q, length, scores


def fmt(x):
    return "0" if x == 0 else f"{x:.4f}"


def show(filename, title, text):
    block = f"\n=== {title} ===\n{text}\n"
    print(block)
    with open("outputs/" + filename, "w") as f:
        f.write(block)


if __name__ == "__main__":
    index = load_index()
    if not index:
        sys.exit("No positional index found, run Part A first.")
    tf, df, idf, wtf, tfidf, lengths, norm = build_matrices(index)

    show("02_tf.txt", "Term frequency (TF)", tf.to_string())
    show("03_df_idf.txt", f"DF and IDF = log10({tf.shape[1]} / DF)",
         pd.DataFrame({"DF": df, "IDF": idf}).to_string(float_format=fmt))
    show("04_weighted_tf.txt", "Weighted TF = 1 + log10(TF)", wtf.to_string(float_format=fmt))
    show("05_tf_idf.txt", "TF-IDF = weighted TF x IDF", tfidf.to_string(float_format=fmt))
    show("06_doc_lengths.txt", "Document vector lengths",
         lengths.rename("length").to_frame().to_string(float_format=fmt))
    show("07_normalized_tf_idf.txt", "Normalized TF-IDF", norm.to_string(float_format=fmt))

    text = ""
    for phrase in QUERIES[:2]:
        text += f'\n"{phrase}"\n'
        for doc, starts in phrase_match(index, phrase).items():
            ranges = token_ranges(starts, len(phrase.split()))
            text += f"  {doc}: starts at {', '.join(map(str, starts))} (tokens {', '.join(ranges)})\n"
    show("08_phrase_matches.txt", "Phrase queries", text)

    text = ""
    for query in QUERIES:
        docs, q, length, scores = run_query(query, index, idf, norm)
        ranked = scores.sort_values(ascending=False, kind="stable")
        text += (f'\nQuery: "{query}"\n'
                 f"Matching documents: {', '.join(docs)}\n"
                 f"Query vector length = {length:.6f}\n"
                 f"{q.to_string(float_format=fmt)}\n\n"
                 f"{scores.rename('similarity').to_frame().to_string(float_format=fmt)}\n"
                 f"Ranking: {' > '.join(ranked.index)}\n")
    show("09_query_ranking.txt", "Similarity and ranking", text)
