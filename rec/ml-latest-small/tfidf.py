import math
import pandas as pd
import numpy as np

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
import sklearn.metrics

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')

users=pd.DataFrame()
users["ID"]=ratings["userId"].unique()
users["ratings"]=ratings.groupby("userId")["rating"].agg(list)
users["rated"]=ratings.groupby("userId")["movieId"].agg(list)

movies["genres"]=movies["genres"].str.split("|")
vectorizer=TfidfVectorizer(
    ngram_range=(1,2),
    min_df=2,
    max_df=0.9
)
movie_tfidf=vectorizer.fit_transform(movies["genres"].map("".join))
def user_profile(user):
    user_ratings=ratings.loc[ratings["userId"]==user]
    vector=np.zeros(movie_tfidf[0].shape[0])
    weight=0
    for r in user_ratings.itertuples():
        vector+=movie_tfidf[r.movieId-1]*r.rating
        weight+=r.rating
    return vector/weight

print(user_profile(1))

for mov in movies.itertuples():
    mv=movie_tfidf[mov.movieId-1].toarray().squeeze()
    uv=np.array(user_profile(1)).squeeze()
    sim=(mv@uv)/(np.linalg.norm(mv)*np.linalg.norm(uv))
    print(mov.movieId,sim)