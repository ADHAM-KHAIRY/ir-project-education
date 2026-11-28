"""Part A - build the positional index with Spark.

For every word we store the documents it is in and its positions (first word = 1).
Result goes to outputs/positional_index/ and is used by Part B.

Run:  spark-submit src/positional_index.py
"""
import os
import shutil

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("PositionalIndex").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("WARN")


def words_with_positions(file):
    """(path, text) -> [((word, doc), position), ...]"""
    path, text = file
    doc = os.path.basename(path).replace(".txt", "")          # "d5"
    return [((word, doc), pos) for pos, word in enumerate(text.lower().split(), start=1)]


index = (
    sc.wholeTextFiles("data/d*.txt")                          # one record per file
    .flatMap(words_with_positions)
    .groupByKey()                                             # (word, doc) -> positions
    .map(lambda x: (x[0][0], (x[0][1], sorted(x[1]))))        # word -> (doc, positions)
    .groupByKey()                                             # word -> all its docs
    .mapValues(lambda docs: sorted(docs, key=lambda d: int(d[0][1:])))   # d1, d2, ... d10
    .sortByKey()                                              # words in a-z order
    .collect()
)

os.makedirs("outputs", exist_ok=True)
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
