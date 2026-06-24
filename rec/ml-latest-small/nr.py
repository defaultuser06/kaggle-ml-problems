import pandas as pd
import numpy as np
import torch
import torch.nn as nn

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')
users=ratings["userId"].unique()

movie_id2pos=dict(zip(movies["movieId"],range(len(movies))))


nu=len(users)
ni=len(movies)
dim=2
hs=3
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
optimizer=torch.optim.Adam(model.parameters(),lr=0.01)
uids=[]
tids=[]
rate=[]

for r in ratings.itertuples():
    uids.append(r.userId-1)
    tids.append(movie_id2pos[r.movieId])
    rate.append(r.rating)

uids=torch.tensor(uids,dtype=torch.long)
tids=torch.tensor(tids,dtype=torch.long)
rate=torch.tensor(rate,dtype=torch.float)
for epoch in range(500):
    optimizer.zero_grad()
    pred=model(uids,tids)
    loss=criterion(pred,rate)
    loss.backward()
    optimizer.step()
    print(epoch)
U=model.user_emb.weight.detach().numpy()
V=model.item_emb.weight.detach().numpy()
print(U)
print(V)
print(U@V.T)