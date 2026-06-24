import pandas as pd
import numpy as np
import math

data=pd.read_csv("netflix_titles.csv")
ndoc=len(data)

data["description"]=data["description"].str.split().explode().str.lower().str.strip(",.?!\"'").groupby(level=0).agg(list)
word_rel=pd.Series()
word_doc_count=data["description"].explode().value_counts()
nwords=len(word_doc_count)

for row in data.itertuples():
    assert type(row.description)==list
    rel={}
    for word in np.unique(row.description):
        word=word.strip(",.")
        word_frq=row.description.count(word)/len(row.description)
        word_relevance = word_frq*math.log(ndoc/word_doc_count[word])
        # print(f"Movie \"{row.title}\" word \"{word}\" relevance {word_relevance*100:.2f} frq {word_frq} wc {word_doc_count[word]}")
        rel[word]=word_relevance
    word_rel[row.Index]=rel

data["word_rel"]=word_rel

watched = [
    "The Matrix"
]
scores=pd.Series()
for i,row in enumerate(data.itertuples()):
    # calculate score for each movie
    score=0
    for movie in watched:
        mv=data[data["title"]==movie].iloc[0]
        # compare row with mv
        for word in row.word_rel.keys():
            score+=row.word_rel[word]*mv.word_rel.get(word,0)
    scores[i]=score
recs=pd.DataFrame()
recs["title"]=data["title"]
recs["score"]=scores
recs=recs.sort_values("score",ascending=False)
for i,r in enumerate(recs.itertuples()):
    print(f"{i+1}. {r.title} {r.score:.2f}")
    if i>10:
        break