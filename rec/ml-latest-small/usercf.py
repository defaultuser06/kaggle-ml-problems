import pandas as pd
import numpy as np

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')

users=pd.DataFrame()
users["ID"]=ratings["userId"].unique()

users["vct"]=0
users["vct"]=users["vct"].apply(lambda x:np.zeros(len(movies)))
users["avg"]=np.array(ratings.groupby("userId")["rating"].mean())
movieIDs=movies["movieId"].unique()
movie2i = dict(zip(movieIDs, range(len(movieIDs))))

for r in ratings.itertuples():
    users.iloc[r.userId-1]["vct"][movie2i[r.movieId]]=r.rating

print(users.head())

def user_similarity(u1,u2):
    u1v=users.iloc[u1-1]["vct"]-users.iloc[u1-1]["avg"]
    u2v=users.iloc[u2-1]["vct"]-users.iloc[u2-1]["avg"]
    return u1v@u2v/(np.linalg.norm(u1v)*np.linalg.norm(u2v))

def user_predict(u1):
    pred=np.zeros(len(movies))
    pred_weight=np.zeros(len(movies))
    for user in users["ID"]:
        us=max(0,user_similarity(u1,user))
        pred+=us*(users.iloc[user-1]["vct"]-users.iloc[user-1]["avg"])
        # pred_weight+=us*(users.iloc[user-1]["vct"]>0)
        pred_weight+=us
    return pred/pred_weight+users.iloc[u1-1]["avg"]

rec=user_predict(1)
print(np.argmax(rec),rec[np.argmax(rec)])
print(rec)
print(user_similarity(1,5))