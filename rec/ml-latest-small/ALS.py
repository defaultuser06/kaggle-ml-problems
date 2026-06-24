import numpy as np
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')

spark = SparkSession.builder.getOrCreate()
users=ratings["userId"].unique()

movie_id2pos=dict(zip(movies["movieId"],range(len(movies))))
user_id2pos=dict(zip(users,range(len(users))))

ratings,ratings2=train_test_split(ratings,test_size=0.2)

df=spark.createDataFrame(
    (
        (movie_id2pos[r.movieId],user_id2pos[r.userId],r.rating)
        for r in ratings.itertuples()
    ),["movieId","userId","rating"]
)
test_df=spark.createDataFrame(
    (
        (movie_id2pos[r.movieId],user_id2pos[r.userId],r.rating)
        for r in ratings2.itertuples()
    ),["movieId","userId","rating"]
)
als=ALS(userCol="userId",itemCol="movieId",ratingCol="rating",rank=10)
model=als.fit(df)

pred=model.transform(test_df)
pred=pred.dropna()
evaluator=RegressionEvaluator(
    metricName="mse",
    labelCol="rating",
    predictionCol="prediction"
)
mse=evaluator.evaluate(pred)
print(mse)