from gensim.models import Word2Vec

import pandas as pd
import numpy as np

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')
users=pd.DataFrame()
users["userId"]=ratings["userId"].unique()
users["hist"]=0
users["hist"]=users["hist"].apply(lambda x:[])

for r in ratings.itertuples():
    users.iloc[r.userId-1]["hist"].append(str(r.movieId))

users["history"]=users["hist"].apply(" ".join)
print(users.head())
model=Word2Vec(
    sentences=users["history"],
    vector_size=10,
    window=5,
    min_count=1,
    sg=1,
    negative=10,
    workers=4,
    epochs=15
)

print(model.wv["1"])

def userprofile(user_id):
    user_movies=ratings[ratings["userId"]==user_id]["movieId"].astype(str)
    movie_vecs=[model.wv[m] for m in user_movies if m in model.wv]
    movie_wgts=[m.rating for m in ratings[ratings["userId"]==user_id].itertuples() if str(m.movieId) in model.wv]
    # return np.mean(movie_vecs,axis=0)
    return np.average(movie_vecs,weights=movie_wgts,axis=0)

def recommend(user):
    uv=userprofile(user)
    cd=model.wv.similar_by_vector(uv)
    return cd

print(model.wv.most_similar("1"))
print(userprofile(1))
print(recommend(1))