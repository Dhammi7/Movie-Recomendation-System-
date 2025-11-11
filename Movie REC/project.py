
%%writefile app.py
import streamlit as st
import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


# ============================TMDB,
# CONFIGURATION,TF-IDF , COSINE
# ============================
API_KEY = "7c9eb163cdedc997415490aed2d02c28"   # <-- Replace with your TMDB key
BASE = "https://api.themoviedb.org/3"

# ============================
# STREAMLIT UI INITIALIZATION & API KEY CHECK
# This must happen early before any API calls are made.
# ============================
st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 Movie Recommendation System (ML Powered)")

if API_KEY == "YOUR_TMDB_API_KEY":
    st.error("Please replace 'YOUR_TMDB_API_KEY' with your actual TMDB API key in the `app.py` file.")
    st.markdown("You can get an API key from [TMDB](https://www.themoviedb.org/documentation/api).")
    st.stop() # Stop the Streamlit app execution here


# ============================
# TMDB API FUNCTION
# ============================
def tmdb_get(path, params=None):
    if params is None:
        params = {}
    params["api_key"] = API_KEY
    try:
        response = requests.get(f"{BASE}{path}", params=params)
        response.raise_for_status() # Raise an exception for HTTP errors (4xx or 5xx)
        return response.json()
    except requests.exceptions.HTTPError as http_err:
        st.error(f"HTTP error occurred: {http_err} - Check your API key or network connection.")
        st.stop()
    except requests.exceptions.ConnectionError as conn_err:
        st.error(f"Connection error occurred: {conn_err} - Check your internet connection.")
        st.stop()
    except Exception as err:
        st.error(f"An unexpected error occurred during API call: {err}")
        st.stop()
    return {} # Return an empty dict if an error occurred and st.stop() wasn't called (shouldn't happen with st.stop())


def get_genre_map():
    data = tmdb_get("/genre/movie/list", {"language": "en-US"})
    return {g["id"]: g["name"] for g in data.get("genres", [])}


def fetch_pages(path, pages, common_params):
    results = []
    # tqdm is for console output, which Streamlit doesn't show directly. Removed for Streamlit context.
    for p in range(1, pages + 1):
        params = dict(common_params)
        params["page"] = p
        try:
            data = tmdb_get(path, params)
            results.extend(data.get("results", []))
        except Exception as e:
            # st.error already handled in tmdb_get, so just log the issue if needed
            print(f"Error fetching page {p} for path {path}: {e}")
            pass # Continue to next page
    return results


def build_corpus():
    common = {"language": "en-US"}

    movies = []
    # If tmdb_get stops the app, these lines won't be reached.
    movies += fetch_pages("/movie/popular", 10, common)
    movies += fetch_pages("/movie/top_rated", 10, common)
    movies += fetch_pages("/movie/now_playing", 10, common)
    movies += fetch_pages("/movie/upcoming", 10, common)

    df = pd.DataFrame([{
        "id": m.get("id"),
        "title": m.get("title", ""),
        "overview": m.get("overview", ""),
        "genre_ids": m.get("genre_ids", []) if "genre_ids" in m else [],
        "poster": m.get("poster_path", None),
        "rating": m.get("vote_average", 0.0),
        "release_date": m.get("release_date", "")
    } for m in movies if m.get("id")])

    # Ensure genre_ids ALWAYS exists, especially if no movies were found
    if "genre_ids" not in df.columns:
        df["genre_ids"] = [[] for _ in range(len(df))]

    return df.drop_duplicates("id").reset_index(drop=True)


# ============================
# BUILD DATASET (Only if API key is valid)
# ============================
genre_map = get_genre_map()
corpus_df = build_corpus()

# Check if corpus_df is empty even after API key check and fetching attempts
if corpus_df.empty:
    st.error("Could not load movie data. This might be due to no results from TMDB, or an issue with data parsing.")
    st.stop()

corpus_df["genres_text"] = corpus_df["genre_ids"].apply(
    lambda ids: " ".join(genre_map.get(i, "") for i in (ids if isinstance(ids, list) else []))
)

# Explicitly ensure columns exist before concatenation as a defensive measure
for col in ["title", "genres_text", "overview"]:
    if col not in corpus_df.columns:
        corpus_df[col] = "" # Add missing column with empty string defaults

corpus_df["combined_text"] = (
    corpus_df["title"] + " " + corpus_df["genres_text"] + " " + corpus_df["overview"]
)

# ============================
# VECTORIZE TEXT (TF-IDF)
# ============================
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
tfidf = vectorizer.fit_transform(corpus_df["combined_text"])
cosim = cosine_similarity(tfidf, tfidf)


# ============================
# SEARCH MOVIE ON TMDB
# ============================
def search_movie(query):
    data = tmdb_get("/search/movie", {"query": query, "language": "en-US"})
    results = data.get("results", [])
    return results[0] if results else None


# ============================
# RECOMMEND MOVIES
# ============================
def recommend_movies(movie_name, top_k=10):
    movie = search_movie(movie_name)
    if not movie:
        return None

    movie_id = movie["id"]
    title = movie["title"]
    overview = movie.get("overview", "")
    genre_ids = movie.get("genre_ids", [])

    q_text = title + " " + " ".join(genre_map.get(i, "") for i in genre_ids) + " " + overview
    q_vec = vectorizer.transform([q_text])

    scores = cosine_similarity(q_vec, tfidf)[0]
    indices = scores.argsort()[::-1][:top_k + 1]

    recs = corpus_df.iloc[indices]
    recs = recs[recs["id"] != movie_id]  # remove searched movie

    return recs


movie_name = st.text_input("Enter movie name (e.g., Inception, Avatar, Interstellar)")

if st.button("Recommend"):
    results = recommend_movies(movie_name)

    if results is None or results.empty:
        st.error("❌ Movie not found. Try another one.")
    else:
        st.subheader(f"✅ Recommended Movies similar to: **{movie_name}**")

        posters_base = "https://image.tmdb.org/t/p/w500/"
        #Cosine Similarity TF-IDF Vectorizer

        cols = st.columns(5)

        display_count = 0
        for index, row in results.iterrows():
            if display_count >= len(cols) * 2: # Limit displayed recommendations to 10
                break
            with cols[display_count % len(cols)]:
                if row["poster"]:
                    st.image(posters_base + row["poster"], use_container_width=True)
                else:
                    st.image("https://via.placeholder.com/200x300.png?text=No+Image", use_container_width=True) # Placeholder for missing poster
                st.markdown(f"**{row['title']}**")
                st.write(f"⭐ Rating: {row['rating']:.1f} ⭐") # Format rating to one decimal place
                st.write(f"📅 Release: {row['release_date']}")
            display_count += 1