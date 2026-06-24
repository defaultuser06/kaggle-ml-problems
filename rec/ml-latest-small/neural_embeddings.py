import math
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')

userIds=ratings["userId"].unique()
user_id2pos=dict(zip(userIds,range(len(userIds))))
movie_id2pos=dict(zip(movies["movieId"],range(len(movies))))
moviePos=movies["movieId"].map(movie_id2pos)

ratings,ratings2=train_test_split(ratings,test_size=0.2)

nu=len(userIds)+1
ni=len(movies)+1
dim=12
class NRec(nn.Module):
    def __init__(self,nu,ni,d):
        super().__init__()
        self.user_emb=nn.Embedding(nu,d)
        self.item_emb=nn.Embedding(ni,d)
        self.model=nn.Sequential(
            nn.Linear(d*2,10),
            nn.ReLU(),
            nn.Linear(10,1)
        )
    def forward(self,u,i):
        U=self.user_emb(u)
        V=self.item_emb(i)
        x=torch.cat([U,V],dim=1)
        s=self.model(x)
        return s.squeeze()

model=NRec(nu,ni,dim)
criterion=nn.MSELoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=1e-5)

uids=torch.tensor(ratings['userId'].map(user_id2pos).astype(int),dtype=torch.long)
tids=torch.tensor(ratings['movieId'].map(movie_id2pos).astype(int),dtype=torch.long)
rate=torch.tensor(ratings['rating'],dtype=torch.float)

for epoch in range(150):
    optimizer.zero_grad()
    pred=model(uids,tids)
    loss=criterion(pred,rate)
    loss.backward()
    optimizer.step()
    print(loss)
U=model.user_emb.weight.detach().numpy()
V=model.item_emb.weight.detach().numpy()
se=0
with torch.no_grad():
    for rating in ratings2.itertuples():
        u=user_id2pos[rating.userId]
        i=movie_id2pos[rating.movieId]
        rs=model(torch.tensor([u]),torch.tensor([i]))
        se+=(rs.item()-rating.rating)**2
print(np.sqrt(se/len(ratings2)))