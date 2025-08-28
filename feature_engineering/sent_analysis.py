# %%
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import nltk
nltk.download('words')
from nltk.corpus import words

import sys
assert sys.version_info >= (3, 5) # make sure we have Python 3.5+

from pyspark.sql import SparkSession, Row
from pyspark.sql.functions import col, lit, udf, count, avg
from pyspark.sql.types import ArrayType, FloatType

# %%
sentAnalyzer = SentimentIntensityAnalyzer()

spark = SparkSession.builder.appName('Sentiment').getOrCreate()
spark.sparkContext.setLogLevel('WARN')
sc = spark.sparkContext

# %%
def get_vader_sent(review):
    sentiment = sentAnalyzer.polarity_scores(review)
    return [sentiment["neg"], sentiment["neu"], sentiment["pos"], sentiment["compound"]]

vaderSentimentUDF = udf(lambda x: get_vader_sent(x),ArrayType(FloatType()))

# %%
joined_df = spark.read.parquet("733/joined_data")
joined_df.cache()
sent_df = joined_df.select([col('text'),col('title'),col('id'),col('category')]).repartition(100)

# %%
sent_df = sent_df \
    .withColumn("title_sent", vaderSentimentUDF(col("title"))) \
    .withColumn("title_negative", col("title_sent").getItem(0)) \
    .withColumn("title_neutral", col("title_sent").getItem(1)) \
    .withColumn("title_positive", col("title_sent").getItem(2)) \
    .withColumn("title_compound", col("title_sent").getItem(3)) \
    .drop(col("title_sent"))

sent_df = sent_df \
    .withColumn("text_sent", vaderSentimentUDF(col("text"))) \
    .withColumn("text_negative", col("text_sent").getItem(0)) \
    .withColumn("text_neutral", col("text_sent").getItem(1)) \
    .withColumn("text_positive", col("text_sent").getItem(2)) \
    .withColumn("text_compound", col("text_sent").getItem(3)) \
    .drop(col("text_sent"))

# %%
from textblob import TextBlob

def get_textblob_sent(review):
    blob = TextBlob(review)
    return [blob.sentiment.polarity, blob.sentiment.subjectivity]

blobSentimentUDF = udf(lambda x: get_textblob_sent(x),ArrayType(FloatType()))

# %%
sent_df = sent_df \
    .withColumn("title_blob", blobSentimentUDF(col("title"))) \
    .withColumn("title_polarity", col("title_blob").getItem(0)) \
    .withColumn("title_subjectivity", col("title_blob").getItem(1)) \
    .drop(col("title_blob"))

sent_df = sent_df \
    .withColumn("text_blob", blobSentimentUDF(col("text"))) \
    .withColumn("text_polarity", col("text_blob").getItem(0)) \
    .withColumn("text_subjectivity", col("text_blob").getItem(1)) \
    .drop(col("text_blob"))

# %%
sent_df = sent_df.drop(col("text"), col("title"))
sent_df.show(10)
# sent_df.write.mode('overwrite').parquet('733/sent_data_labeled')
sent_df.write.option("header",True).mode('overwrite').csv("733/sentdatacsv")
sent_df.drop(col("category")).write.mode('overwrite').parquet('733/sent_data')


