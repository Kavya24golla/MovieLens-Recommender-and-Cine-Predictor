import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity


movies = pd.read_csv("u.item", sep="|", header=None, encoding="latin-1", usecols=[0, 1], names=["item_id", "title"])


ratings = pd.read_csv("u.data", sep="\t", header=None, names=["user_id", "item_id", "rating", "timestamp"])


user_item_matrix = ratings.pivot(index="user_id", columns="item_id", values="rating").fillna(0)


try:
    with open("user_similarity.pkl", "rb") as f:
        user_similarity = pickle.load(f)
except FileNotFoundError:
    user_similarity = cosine_similarity(user_item_matrix)
    with open("user_similarity.pkl", "wb") as f:
        pickle.dump(user_similarity, f)


def predict_rating(user_id, movie_id):
    sim_scores = user_similarity[user_id]
    movie_ratings = user_item_matrix[movie_id]
    numerator = np.dot(sim_scores, movie_ratings)
    denominator = np.sum(np.abs(sim_scores))
    if denominator == 0:
        return 0
    return numerator / denominator

def top_n_movies(user_id, n=5):
    user_ratings = user_item_matrix.iloc[user_id]
    unseen_movies = user_ratings[user_ratings == 0].index
    preds = [predict_rating(user_id, movie_id) for movie_id in unseen_movies]
    top_idx = np.argsort(preds)[-n:][::-1]
    top_movies = [movies[movies['item_id']==unseen_movies[i]]['title'].values[0] for i in top_idx]
    return top_movies

st.title("Movie Recommendation Demo 🎬")

user_id = st.number_input("Enter User ID (0-{})".format(len(user_item_matrix)-1), min_value=0, max_value=len(user_item_matrix)-1, value=0)
movie_name_input = st.selectbox("Choose a Movie", options=movies['title'])


movie_id_input = movies[movies['title'] == movie_name_input]['item_id'].values[0]


if st.button("Predict Rating"):
    rating = predict_rating(user_id, movie_id_input)
    st.write(f"Predicted rating of user {user_id} for movie **{movie_name_input}**: {rating:.2f}")


if st.button("Show Top 5 Recommendations"):
    recommendations = top_n_movies(user_id, n=5)
    st.write(f"Top 5 movie recommendations for user {user_id}:")
    for i, title in enumerate(recommendations, 1):
        st.write(f"{i}. {title}")

