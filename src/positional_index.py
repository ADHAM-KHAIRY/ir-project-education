"""Part A: positional index with Spark.

Tokens are lowercased and split on whitespace, positions start at 1.
Writes outputs/positional_index/ (input of Part B) and prints the index.

    spark-submit --master spark://spark-master:7077 src/positional_index.py
"""
import os
import shutil

from pyspark.sql import SparkSession

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
INDEX_DIR = os.path.join(OUT, "positional_index")


def tokenize(record):
    """(path, text) -> ((term, doc), position) for every token."""
    path, text = record
    doc = os.path.basename(path)[:-len(".txt")]
    for pos, term in enumerate(text.lower().split(), start=1):
        yield (term, doc), pos


def to_line(entry):
    """('online', [('d1', [1]), ('d5', [1, 5, 8])]) -> 'online<TAB>d1:1;d5:1,5,8'"""
    term, postings = entry
    return term + "\t" + ";".join(
        doc + ":" + ",".join(map(str, positions)) for doc, positions in postings)


def main():
    spark = SparkSession.builder.appName("PositionalIndex").getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("WARN")

    os.makedirs(OUT, exist_ok=True)
    shutil.rmtree(INDEX_DIR, ignore_errors=True)  # saveAsTextFile does not overwrite

    # one record per file, so positions are counted inside each document
    files = sc.wholeTextFiles("file://" + os.path.join(ROOT, "d[0-9]*.txt"))

    index = (
        files.flatMap(tokenize)
        .groupByKey()                                    # (term, doc) -> positions
        .map(lambda kv: (kv[0][0], (kv[0][1], sorted(kv[1]))))
        .groupByKey()                                    # term -> [(doc, positions)]
        .mapValues(lambda docs: sorted(docs, key=lambda d: int(d[0][1:])))  # d1..d10
        .sortByKey()
        .cache()
    )

    index.map(to_line).coalesce(1).saveAsTextFile("file://" + INDEX_DIR)

    rows = index.collect()
    width = max(len(term) for term, _ in rows) + 2
    lines = ["Term".ljust(width) + "Document IDs and positions"]
    for term, postings in rows:
        docs = "; ".join(f"{doc}: {', '.join(map(str, pos))}" for doc, pos in postings)
        lines.append(term.ljust(width) + docs)
    table = "\n=== Positional index ===\n" + "\n".join(lines) + "\n"

    print(table)
    with open(os.path.join(OUT, "01_positional_index.txt"), "w") as f:
        f.write(table)

    spark.stop()


if __name__ == "__main__":
    main()
