"""Part A - build the positional index with Spark.

For every word we store the documents it is in and its positions (first word = 1).
Result goes to outputs/positional_index/ and is used by Part B.

Run:  spark-submit src/positional_index.py [data-folder]
      (the folder defaults to "data"; any folder of .txt files works)
"""
import os
import re
import shutil
import sys

from pyspark.sql import SparkSession

DATA_DIR = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "data"

spark = SparkSession.builder.appName("PositionalIndex").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("WARN")


def natural_key(name):
    """Sort "d2" before "d10", and plain names like "news" alphabetically."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def words_with_positions(file):
    """(path, text) -> [((word, doc), position), ...]"""
    path, text = file
    doc = os.path.splitext(os.path.basename(path))[0]         # "d5" or "news"
    return [((word, doc), pos) for pos, word in enumerate(text.lower().split(), start=1)]


index = (
    sc.wholeTextFiles(DATA_DIR + "/*.txt")                    # one record per file
    .flatMap(words_with_positions)
    .groupByKey()                                             # (word, doc) -> positions
    .map(lambda x: (x[0][0], (x[0][1], sorted(x[1]))))        # word -> (doc, positions)
    .groupByKey()                                             # word -> all its docs
    .mapValues(lambda docs: sorted(docs, key=lambda d: natural_key(d[0])))   # doc order
    .sortByKey()                                              # words in a-z order
    .collect()
)

os.makedirs("outputs", exist_ok=True)
with open("outputs/dataset_dir.txt", "w") as f:                 # remember which folder this index is from
    f.write(DATA_DIR)
shutil.rmtree("outputs/positional_index", ignore_errors=True)   # Spark will not overwrite

# file for Part B, one line per word:  online<TAB>d1:1;d2:1;d5:1,5,8;d9:1
lines = [word + "\t" + ";".join(doc + ":" + ",".join(map(str, pos)) for doc, pos in docs)
         for word, docs in index]
sc.parallelize(lines, 1).saveAsTextFile("outputs/positional_index")

# the same thing as a table for humans
table = "\n=== Positional index ===\n"
for word, docs in index:
    table += word.ljust(13) + "; ".join(f"{doc}: {', '.join(map(str, pos))}" for doc, pos in docs) + "\n"
print(table)
with open("outputs/01_positional_index.txt", "w") as f:
    f.write(table)

spark.stop()
