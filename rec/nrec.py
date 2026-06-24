import numpy as np
import torch
import torch.nn as nn
matrix=np.array([
    [5,5,5,1,1],
    [4,5,4,1,0],
    [1,1,1,5,5],
    [1,2,1,0,5]
])
nu,ni=matrix.shape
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
for u in range(nu):
    for i in range(ni):
        if matrix[u,i]>0:
            uids.append(u)
            tids.append(i)
            rate.append(matrix[u,i])
uids=torch.tensor(uids,dtype=torch.long)
tids=torch.tensor(tids,dtype=torch.long)
rate=torch.tensor(rate,dtype=torch.float)
for epoch in range(5000):
    optimizer.zero_grad()
    pred=model(uids,tids)
    loss=criterion(pred,rate)
    loss.backward()
    optimizer.step()
U=model.user_emb.weight.detach().numpy()
V=model.item_emb.weight.detach().numpy()
print(U)
print(V)
for u in range(nu):
    for i in range(ni):
        if matrix[u,i]==0:
            pu=torch.tensor([u],dtype=torch.long)
            pi=torch.tensor([i],dtype=torch.long)
            pred=model(pu,pi)
            print(f"predicted rating of user {u} for item {i}: {pred.item():.4f}")