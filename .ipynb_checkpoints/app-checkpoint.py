import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
ratings = pd.read_csv('u.data', sep='\t', names=['user_id', 'item_id', 'rating', 'timestamp'])
ratings = ratings.drop('timestamp', axis=1)
movies = pd.read_csv('u.item', sep='|', names=['item_id','title'], usecols=[0,1], encoding='latin-1')
data = ratings.merge(movies, on='item_id')

# User-item matrix
user_item_matrix = data.pivot_table(index='user_id', columns='item_id', values='rating').fillna(0)
user_similarity = cosine_similarity(user_item_matrix)
user_similarity = pd.DataFrame(user_similarity, index=user_item_matrix.index, columns=user_item_matrix.index)

def predict_rating(user_id, item_id):
    similar_users = user_similarity[user_id]
    item_ratings = user_item_matrix[item_id]
    pred = np.dot(similar_users, item_ratings) / similar_users.sum()
    return pred

# Streamlit UI
st.title("Movie Recommendation Demo")
user_id = st.number_input("Enter User ID (1-943)", min_value=1, max_value=943, value=1)
movie_id = st.number_input("Enter Movie ID (1-1682)", min_value=1, max_value=1682, value=50)

if st.button("Predict Rating"):
    rating = predict_rating(user_id, movie_id)
    movie_title = data[data['item_id']==movie_id]['title'].values[0]
    st.write(f"Predicted rating of user {user_id} for movie **{movie_title}**: {rating:.2f}")
