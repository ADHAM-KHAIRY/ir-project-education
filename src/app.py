"""Web UI - search box, plus a tab for the index and for each table.

Uses the functions of retrieval.py on the positional index made by Part A.

Run:  streamlit run src/app.py
"""
import glob
import os
import re
import subprocess

import pandas as pd
import streamlit as st

from collections import Counter

from retrieval import (build_matrices, fmt, load_index, phrase_match,
                       run_query, token_ranges)

st.set_page_config(page_title="IR Project - Education", layout="wide")
st.title("IR Project - Education version")

# which folder Part A last indexed (survives restarts), overridable this session
def indexed_dir():
    try:
        return open("outputs/dataset_dir.txt").read().strip() or "data"
    except OSError:
        return "data"


# --- Dataset import: point at any folder of .txt files and rebuild with Spark ---
st.sidebar.header("Dataset")
folder = st.sidebar.text_input(
    "Folder of .txt files",
    value=st.session_state.get("data_dir", indexed_dir())).strip().rstrip("/")

if st.sidebar.button("Build positional index with Spark", use_container_width=True):
    if not os.path.isdir(folder):
        st.sidebar.error(f"Folder not found: {folder}")
    elif not glob.glob(f"{folder}/*.txt"):
        st.sidebar.error(f"No .txt files in {folder}")
    else:
        with st.spinner(f"Running Spark on {folder} ..."):
            result = subprocess.run(["spark-submit", "src/positional_index.py", folder],
                                    capture_output=True, text=True)
        if result.returncode != 0:
            st.sidebar.error("Spark failed:")
            st.sidebar.code((result.stderr or result.stdout)[-3000:])
        else:
            st.session_state["data_dir"] = folder
            st.session_state.pop("query", None)   # drop the old dataset's query
            st.rerun()

# the dataset the current index was actually built from
data_dir = st.session_state.get("data_dir", indexed_dir())
st.sidebar.caption(f"Active dataset: `{data_dir}/`")

if not os.path.isdir("outputs/positional_index"):
    st.error("No positional index found. Build one from the sidebar, or run Part A first.")
    st.stop()

index = load_index()
tf, df, idf, wtf, tfidf, lengths, norm = build_matrices(index)


def read_doc(doc):
    with open(f"{data_dir}/{doc}.txt") as f:
        return f.read().strip()


def example_queries(index, n=4):
    """Suggest queries drawn from THIS dataset: the most frequent real phrases
    (adjacent word pairs), padded with frequent single terms. Nothing hardcoded."""
    order = {}                                            # doc -> words in position order
    for word, postings in index.items():
        for doc, positions in postings.items():
            for p in positions:
                order.setdefault(doc, {})[p] = word
    bigrams = Counter()
    for pos_word in order.values():
        words = [pos_word[p] for p in sorted(pos_word)]
        bigrams.update(f"{a} {b}" for a, b in zip(words, words[1:]))

    examples = [phrase for phrase, _ in bigrams.most_common(n)]
    if len(examples) < n:                                # tiny datasets: pad with top terms
        used = set(" ".join(examples).split())
        tf_total = {w: sum(len(p) for p in post.values()) for w, post in index.items()}
        for w, _ in sorted(tf_total.items(), key=lambda kv: -kv[1]):
            if w not in used and len(examples) < n:
                examples.append(w)
    return examples


def matrix(frame):
    floats = frame.select_dtypes("float").columns   # counts stay integers
    st.dataframe(frame.style.format(fmt, subset=floats), height=35 * (len(frame) + 1) + 3)


tabs = st.tabs(["Search", "Positional index", "TF", "DF and IDF", "Weighted TF",
                "TF-IDF", "Normalized TF-IDF", "Documents"])

with tabs[0]:
    examples = example_queries(index)
    st.session_state.setdefault("query", examples[0] if examples else "")

    def set_query(q):
        st.session_state["query"] = q

    if examples:
        st.caption("Examples from this dataset:")
        cols = st.columns(2)
        for i, q in enumerate(examples):
            cols[i % 2].button(q, on_click=set_query, args=(q,), use_container_width=True)

    query = st.text_input("Query", key="query").strip()
    st.caption("A phrase, or two phrases joined with AND / AND NOT (upper case).")

    if query:
        docs, q, length, scores = run_query(query, index, idf, norm)

        left, right = st.columns(2)
        with left:
            st.subheader("Phrase matches")
            for phrase in re.split(r" AND NOT | AND ", query):
                matches = phrase_match(index, phrase)
                st.markdown(f"**{phrase}**")
                if not matches:
                    st.write("no matching documents")
                    continue
                n = len(phrase.split())
                st.dataframe(pd.DataFrame({
                    "start positions": [", ".join(map(str, s)) for s in matches.values()],
                    "token ranges": [", ".join(token_ranges(s, n)) for s in matches.values()],
                }, index=list(matches)))

        with right:
            st.subheader("Query vector")
            st.dataframe(q.rename_axis("term").reset_index()
                         .style.format(fmt, subset=list(q.columns)), hide_index=True)
            st.write(f"Query vector length = {length:.6f}")

        st.subheader("Ranked results")
        if docs:
            ranked = scores.sort_values(ascending=False, kind="stable")
            st.dataframe(pd.DataFrame({
                "rank": range(1, len(ranked) + 1),
                "document": ranked.index,
                "similarity": ranked.map("{:.4f}".format).values,
                "text": [read_doc(d) for d in ranked.index],
            }), hide_index=True)
            st.write("Ranking: " + " > ".join(ranked.index))
        else:
            st.write("No document matches this query.")

with tabs[1]:
    st.dataframe(pd.DataFrame({
        "documents and positions": [
            "; ".join(f"{doc}: {', '.join(map(str, pos))}" for doc, pos in postings.items())
            for postings in index.values()]
    }, index=list(index)), height=35 * (len(index) + 1) + 3)

with tabs[2]:
    matrix(tf)
with tabs[3]:
    matrix(pd.DataFrame({"DF": df, "IDF": idf}))
with tabs[4]:
    matrix(wtf)
with tabs[5]:
    matrix(tfidf)
with tabs[6]:
    st.dataframe(lengths.rename("vector length").to_frame().T.style.format(fmt))
    matrix(norm)
with tabs[7]:
    st.dataframe(pd.DataFrame({"text": [read_doc(d) for d in tf.columns]}, index=tf.columns),
                 height=35 * (tf.shape[1] + 1) + 3)
