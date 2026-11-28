"""Web UI for Part B: search box plus the index and all the matrices.

Uses the functions of retrieval.py on the positional index written by Part A.

    streamlit run src/app.py
"""
import os
import re

import pandas as pd
import streamlit as st

from retrieval import (OUT, QUERIES, ROOT, build_matrices, fmt, load_index,
                       phrase_match, run_query, token_ranges)

st.set_page_config(page_title="IR Project - Education", layout="wide")
st.title("IR Project - Education version")

if not os.path.isdir(os.path.join(OUT, "positional_index")):
    st.error("No positional index found. Run Part A first, then reload this page.")
    st.stop()

index = load_index()
tf, df, idf, wtf, tfidf, lengths, norm = build_matrices(index)


def read_doc(doc):
    with open(os.path.join(ROOT, doc + ".txt")) as f:
        return f.read().strip()


def matrix(frame):
    floats = frame.select_dtypes("float").columns   # counts stay integers
    st.dataframe(frame.style.format(fmt, subset=floats), height=35 * (len(frame) + 1) + 3)


tabs = st.tabs(["Search", "Positional index", "TF", "DF and IDF", "Weighted TF",
                "TF-IDF", "Normalized TF-IDF", "Documents"])

with tabs[0]:
    st.session_state.setdefault("query", QUERIES[0])

    def set_query(q):
        st.session_state["query"] = q

    cols = st.columns(2)
    for i, q in enumerate(QUERIES):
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
