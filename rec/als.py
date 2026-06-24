import numpy as np
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS

spark = SparkSession.builder.getOrCreate()
matrix=[
    [5,5,5,1,1],
    [4,5,4,1,0],
    [1,1,1,5,5],
    [1,2,1,0,5]
]
fm=[]
for u,r in enumerate(matrix):
    for i,rt in enumerate(r):
        if rt>0:
            fm.append((u,i,rt))
df = spark.createDataFrame(
    fm,["u","i","r"]
)
als = ALS(userCol="u", itemCol="i", ratingCol="r",rank=2)
model = als.fit(df)
uf=model.userFactors
tf=model.itemFactors
uf.show()
tf.show()
up=uf.orderBy("id").toPandas()
tp=tf.orderBy("id").toPandas()
U=np.vstack(up["features"].values)
V=np.vstack(tp["features"].values)
print(U,V)
print(U@V.T)