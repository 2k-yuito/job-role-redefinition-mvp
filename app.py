import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans


# =========================
# 定数・前処理
# =========================
CHAR_STOP_WORDS = [
    "する", "こと", "ため", "など", "あり", "ありま", "ます",
    "でき", "できる", "行う", "対応", "担当"
]

WORD_STOP_WORDS = [
    "を", "の", "に", "で", "と",
    "使用", "用いた", "担当", "業務",
    "構築", "設計", "開発"
]


def clean_text(text: str) -> str:
    """char-level 用の軽い前処理"""
    for w in CHAR_STOP_WORDS:
        text = text.replace(w, "")
    return text


# =========================
# Streamlit UI
# =========================
st.title("職種再定義ツール（ローカルMVP）")

st.sidebar.header("分析設定")
N_CLUSTERS = st.sidebar.slider(
    "クラスタ数",
    min_value=2,
    max_value=8,
    value=3,
    step=1
)

st.write("""
このツールは **求人の仕事内容テキストを分析** し、

- 似ている求人
- 職種のまとまり（クラスタ）

を可視化します。
""")


# =========================
# データ読み込み
# =========================
df = pd.read_csv("data/jobs.csv")

df["description"] = (
    df["description"]
    .fillna("")
    .apply(clean_text)
)


# =========================
# 分析用 TF-IDF（char n-gram）
# → 類似度・クラスタリング用
# =========================
char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 4)
)

X_char = char_vectorizer.fit_transform(df["description"])
sim_matrix = cosine_similarity(X_char)


# =========================
# 表示用 TF-IDF（word-level）
# → クラスタ名・共通語用
# =========================
word_vectorizer = TfidfVectorizer(
    analyzer="word",
    token_pattern=r"(?u)\b\w+\b",
    stop_words=WORD_STOP_WORDS
)

X_word = word_vectorizer.fit_transform(df["description"])
word_feature_names = word_vectorizer.get_feature_names_out()


# =========================
# クラスタリング
# =========================
kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_char)


# =========================
# クラスタ名自動生成
# =========================
def generate_cluster_names(X_word, clusters, top_n=2):
    """
    各クラスタの平均TF-IDF上位語から
    人間向けクラスタ名を作る
    """
    cluster_names = {}

    for cluster_id in sorted(set(clusters)):
        cluster_X = X_word[clusters == cluster_id]
        mean_tfidf = cluster_X.mean(axis=0).A1

        top_indices = mean_tfidf.argsort()[::-1][:top_n]
        keywords = [word_feature_names[i] for i in top_indices]

        cluster_names[cluster_id] = "・".join(keywords)

    return cluster_names


def get_common_keywords(X_word, idx1, idx2, top_n=3):
    """2求人間の共通キーワード"""
    v1 = X_word[idx1].toarray()[0]
    v2 = X_word[idx2].toarray()[0]

    common = v1 * v2
    top_indices = common.argsort()[::-1][:top_n]

    return [
        word_feature_names[i]
        for i in top_indices
        if common[i] > 0
    ]


cluster_names = generate_cluster_names(
    X_word,
    df["cluster"].values
)


# =========================
# 求人選択
# =========================
job_title = st.selectbox(
    "求人を選択してください",
    df["title"]
)

idx = df.index[df["title"] == job_title][0]
cluster_id = df.loc[idx, "cluster"]

st.subheader("選択中の求人")
st.write(f"**職種名:** {df.loc[idx, 'job_type']}")
st.write(f"**クラスタ:** {cluster_names[cluster_id]}（Cluster {cluster_id}）")
st.write(df.loc[idx, "description"])


# =========================
# クラスタ情報
# =========================
st.subheader(
    f"実質的な職種群：{cluster_names[cluster_id]}（Cluster {cluster_id}）"
)


# =========================
# 類似求人
# =========================
st.subheader("似ている求人（TF-IDF × コサイン類似度）")

scores = sorted(
    enumerate(sim_matrix[idx]),
    key=lambda x: x[1],
    reverse=True
)

for i, score in scores[1:6]:
    st.write(
        f"- {df.loc[i, 'title']} "
        f"（{df.loc[i, 'job_type']}） "
        f"類似度: {score:.2f}"
    )

    keywords = get_common_keywords(X_word, idx, i)
    if keywords:
        st.caption("共通キーワード： " + " / ".join(keywords))


# =========================
# 同じクラスタの求人
# =========================
st.subheader("同じ職種群（クラスタ）に属する求人")

for _, row in df[df["cluster"] == cluster_id].iterrows():
    st.write(
        f"- {row['title']}（{row['job_type']}）"
    )
