import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import sentence_transformers

movies=pd.read_csv('movies.csv')
ratings=pd.read_csv('ratings.csv')
tags=pd.read_csv('tags.csv')

users=ratings["userId"].unique()

movie_id2pos=dict(zip(movies["movieId"],range(len(movies))))
user_id2pos=dict(zip(users,range(len(users))))
userIds=ratings["userId"].unique()
movieIds=movies["movieId"].unique()

genres=movies["genres"].str.split("|").explode().unique()

ratings,ratings2=train_test_split(ratings,test_size=0.2)

num_users = len(userIds)
num_movies = len(movieIds)

vectorizer=TfidfVectorizer(
    ngram_range=(1,2),
    min_df=2,
    max_df=0.9
)
movie_tfidf=vectorizer.fit_transform(movies["genres"].map("".join))

# 聚合用户 tags，把同一用户的 tags 合并为列表
user_tags = tags.groupby('userId')['tag'].apply(lambda x: list(x)).to_dict()

# 加载轻量 Sentence-BERT，注意CPU和GPU的选择
# sbert = SentenceTransformer('all-MiniLM-L6-v2')
sbert = sentence_transformers.SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
EMB_DIM = 384 # tags嵌入维度的超参数

# 获取用户 tags 的 embedding
def encode_user_tags(tag_list):
    if not tag_list:
        return np.zeros(EMB_DIM)
    text = ". ".join(str(t) for t in tag_list)
    emb = sbert.encode(text, convert_to_numpy=True, show_progress_bar=False)
    return emb

# 编码所有已知用户
user_tag_emb = pd.Series()
for uid in ratings['userId'].unique():
    tags_list = user_tags.get(uid, []) #如果uid不存在，抛出[]空列表
    user_tag_emb[uid] = torch.from_numpy(encode_user_tags(tags_list))

# 全局平均用户向量（新用户预测时的可选兜底）
global_avg_user = np.mean(list(user_tag_emb), axis=0)

def user_vector(user_id):
    user_ratings=ratings.loc[ratings["userId"]==user_id]
    vector=0
    weight=0
    for r in user_ratings.itertuples(): 
        mvidf=movie_tfidf[movie_id2pos[r.movieId]].toarray()[0,:]
        vector+=mvidf*r.rating
        weight+=r.rating
    return torch.from_numpy(vector/weight)

user_avg=ratings.groupby("userId")["rating"].mean()
ratings["corrected"]=ratings["rating"]-ratings["userId"].map(user_avg)

def masked_mse(pred, target):
    m = target != 0
    return ((pred[m] - target[m]) ** 2).mean()

class AutoRec(nn.Module):
    def __init__(self, num_movies, width, hidden=512, latent=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(num_movies, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, latent),
            nn.ReLU()
        )
        self.decoder = nn.Linear(latent+width+len(user_tag_emb[uid]), num_movies)

    def forward(self, ratings, genres, user_tfidf, user_ratings):
        z = torch.cat([self.encoder(ratings),genres,user_tfidf, user_ratings],dim=1)
        return self.decoder(z)

def corrupt(x, p=0.3):
    keep = (torch.rand_like(x) > p) & (x != 0)
    return x * keep

device = "cuda" if torch.cuda.is_available() else "cpu"

user_movieIDs=ratings.groupby("userId")["movieId"]
user_genrev=pd.Series()
user_tfidfv=pd.Series()
for u in userIds:
    user_movies=movies.loc[movies["movieId"].isin(user_movieIDs.get_group(u))]
    user_genres=user_movies["genres"].str.split("|").explode().value_counts()
    gv=torch.zeros(len(genres))
    for genreI,genre in enumerate(genres):
        gv[genreI]=user_genres.get(genre,0)
    user_genrev[u]=gv/user_genres.sum()
    user_tfidfv[u]=user_vector(u)

R = torch.zeros(len(userIds), len(movieIds))
R2 = torch.zeros(len(userIds), len(movieIds))

for r in ratings.itertuples():
    R[user_id2pos[r.userId], movie_id2pos[r.movieId]] = r.rating
for r in ratings2.itertuples():
    R2[user_id2pos[r.userId], movie_id2pos[r.movieId]] = r.rating

mask = R > 0
mask2=R2>0
user_means = (R.sum(1) / mask.sum(1).clamp(min=1)).unsqueeze(1)
R_centered = torch.where(mask, R - user_means, torch.zeros_like(R))
R2_centered=torch.where(mask2,R2-user_means,torch.zeros_like(R2))

user_genrev=torch.stack(user_genrev[userIds].tolist()).float()
user_tfidfv=torch.stack(user_tfidfv[userIds].tolist()).float()
user_tagv=torch.stack(user_tag_emb[userIds].tolist()).float()
dataset = TensorDataset(
    R_centered,
    user_genrev,
    user_tfidfv,
    user_tagv
)
dataset2= TensorDataset(
    R2_centered,
    user_genrev,
    user_tfidfv,
    user_tagv
)
loader = DataLoader(dataset, batch_size=128, shuffle=True)
print("start")
model_autorec = AutoRec(num_movies,user_genrev.shape[1]+user_tfidfv.shape[1],hidden=256,latent=128).to(device)
opt = torch.optim.Adam(model_autorec.parameters(), lr=1e-3, weight_decay=2e-3)
epochs = 50
for epoch in range(epochs):
    model_autorec.train()
    total_loss = 0

    for (x,g,u,t) in loader:
        x = x.to(device)
        x_corrupt = corrupt(x)

        pred = model_autorec(x_corrupt,g,u,t)
        loss = masked_mse(pred, x)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()

    print(f"epoch {epoch:02d} loss {total_loss/len(loader):.4f}")

model_autorec.eval()
total_loss = 0
dl=DataLoader(dataset2, batch_size=128)
for (x,g,u,t) in dl:
    x = x.to(device)

    pred = model_autorec(x,g,u,t)
    loss = masked_mse(pred, x)

    total_loss += loss.item()
print(total_loss/len(dl))