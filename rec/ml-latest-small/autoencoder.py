import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

ratings = pd.read_csv("ratings.csv")

# map ids to contiguous indices
user_ids = ratings.userId.unique()
movie_ids = ratings.movieId.unique()

user2idx = {u:i for i,u in enumerate(user_ids)}
movie2idx = {m:i for i,m in enumerate(movie_ids)}

num_users = len(user_ids)
num_movies = len(movie_ids)

# train / test split on interactions
train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42)

R = torch.zeros(num_users, num_movies)

for r in train_df.itertuples():
    R[user2idx[r.userId], movie2idx[r.movieId]] = r.rating

mask = R > 0
user_means = (R.sum(1) / mask.sum(1).clamp(min=1)).unsqueeze(1)
R_centered = torch.where(mask, R - user_means, torch.zeros_like(R))

def masked_mse(pred, target):
    m = target != 0
    return ((pred[m] - target[m]) ** 2).mean()

class AutoRec(nn.Module):
    def __init__(self, num_movies, hidden=512, latent=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(num_movies, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, latent),
            nn.ReLU()
        )
        self.decoder = nn.Linear(latent, num_movies)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

def corrupt(x, p=0.3):
    keep = (torch.rand_like(x) > p) & (x != 0)
    return x * keep

device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoRec(num_movies,hidden=5,latent=3).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=2e-4)

dataset = TensorDataset(R_centered)
loader = DataLoader(dataset, batch_size=128, shuffle=True)

xl=[]
for r in test_df.itertuples():
    u = user2idx.get(r.userId)
    m = movie2idx.get(r.movieId)
    if u is None or m is None:
        continue

    x = R_centered[u].unsqueeze(0).to(device)
    xl.append(x)

epochs = 150
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for (x,) in loader:
        x = x.to(device)
        x_corrupt = corrupt(x)

        pred = model(x_corrupt)
        loss = masked_mse(pred, x)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()

    print(f"epoch {epoch:02d} loss {total_loss/len(loader):.4f}")

@torch.no_grad()
def recommend(user_id, k=10):
    u = user2idx[user_id]
    x = R_centered[u].unsqueeze(0).to(device)

    pred = model(x).squeeze(0).cpu()
    pred = pred + user_means[u]

    pred[R[u] > 0] = -1e9
    topk = torch.topk(pred, k).indices

    return [movie_ids[i] for i in topk]

model.eval()
se = []

with torch.no_grad():
    for r in test_df.itertuples():
        u = user2idx.get(r.userId)
        m = movie2idx.get(r.movieId)
        if u is None or m is None:
            continue

        x = R_centered[u].unsqueeze(0).to(device)
        pred = model(x)[0, m].cpu() + user_means[u]
        se.append((pred.item() - r.rating) ** 2)

rmse = np.sqrt(np.mean(se))
print("Test RMSE:", rmse)

se=[]
with torch.no_grad():
    i=0
    for r in train_df.itertuples():
        u = user2idx.get(r.userId)
        m = movie2idx.get(r.movieId)
        if u is None or m is None:
            continue

        x = R_centered[u].unsqueeze(0).to(device)
        pred = model(x)[0, m].cpu() + user_means[u]
        se.append((pred.item() - r.rating) ** 2)
        i+=1
        if i==500:
            break

rmse = np.sqrt(np.mean(se))
print("Train RMSE:", rmse)