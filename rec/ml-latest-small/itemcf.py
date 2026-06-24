import pandas as pd
import numpy as np

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')

users=pd.DataFrame()
users["ID"]=ratings["userId"].unique()

movies["vct"]=0
movies["vct"]=movies["vct"].apply(lambda x:np.zeros(len(users)))
movie2pos=dict(zip(movies["movieId"],range(len(movies))))

for r in ratings.itertuples():
    movies.iloc[movie2pos[r.movieId]]["vct"][r.userId-1]=r.rating

def movie_similarity(m1,m2):
    m1v=movies.iloc[m1]["vct"]
    m2v=movies.iloc[m2]["vct"]
    return m1v@m2v/(np.linalg.norm(m1v)*np.linalg.norm(m2v))

def rec(user,movie):
    sco=0
    wg=0
    for r in ratings.loc[ratings["userId"]==user].itertuples():
        sco+=movie_similarity(movie,r.movieId)*r.rating
        wg+=1
    return sco/wg

print(movie_similarity(1,5))

for mv in movies.itertuples():
    print(mv.movieId,mv.title,rec(1,mv.movieId))

print(movies.head())