import pandas as pd
from janome.tokenizer import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

t = Tokenizer()

def tokenize(text):
    return [token.surface for token in t.tokenize(text)]

# データ読み込み
df = pd.read_csv("data/jobs.csv")

# TF-IDF（日本語対応）
vectorizer = TfidfVectorizer(tokenizer=tokenize)
X = vectorizer.fit_transform(df["description"])

# 類似度計算
sim = cosine_similarity(X)

def show_similar(job_id, top_n=3):
    idx = df.index[df["id"] == job_id][0]
    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\n【基準求人】{df.loc[idx, 'title']}")
    for i, score in scores[1:top_n+1]:
        print(f"- {df.loc[i, 'title']}（類似度: {score:.2f}）")

show_similar(1)
