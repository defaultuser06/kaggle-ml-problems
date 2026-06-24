import torch
import torch.nn as nn

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

movies=pd.read_csv('movies.csv')
ratings_csv=pd.read_csv('ratings.csv')
ratings,ratings2=train_test_split(ratings_csv,test_size=0.2)
tags=pd.read_csv('tags.csv')
users=pd.DataFrame()
users["userId"]=ratings["userId"].unique()

movie_id2pos=dict(zip(movies["movieId"],range(len(movies))))

users["histmatrix"]=0
users["histmatrix"]=users["histmatrix"].apply(lambda _:torch.zeros(len(movies)))

for r in ratings.itertuples():
    users.iloc[r.userId-1]["histmatrix"][movie_id2pos[r.movieId]]=r.rating

def criterion(pred,target):
    nonzero=target>0
    return nn.functional.mse_loss(pred[nonzero],target[nonzero])

model = nn.Sequential(
    nn.Linear(len(movies),20),
    nn.ReLU(),
    nn.Linear(20,20),
    nn.ReLU(),
    nn.Linear(20,len(movies))
)

opt=torch.optim.Adam(model.parameters(),lr=0.01)
for epoch in range(10):
    for user in users.itertuples():
        opt.zero_grad()
        pred=model(user.histmatrix)
        loss=criterion(pred,user.histmatrix)
        loss.backward()
        opt.step()
    print(epoch)

def recommend(userId):
    uv=users.iloc[userId-1]["histmatrix"]
    cd=model(uv)
    return cd

for rating in ratings2.itertuples():
    user_recs=recommend(rating.userId)
    ur=user_recs[movie_id2pos[rating.movieId]]
    print(rating.rating,ur.item())

print(recommend(1))
print(recommend(1)-users.iloc[1-1]["histmatrix"])