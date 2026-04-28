import streamlit as st
import pandas as pd
import ast
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# 🔑 API KEY
# =========================
API_KEY = "8a7df939"

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="🎬 Movie Recommender", layout="wide")

# =========================
# 🎨 ADVANCED UI
# =========================
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #141e30, #243b55);
    color: white;
    font-family: 'Segoe UI', sans-serif;
}

/* Title */
.title {
    text-align: center;
    font-size: 55px;
    font-weight: bold;
    color: #ffcc70;
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 20px;
    color: #dcdcdc;
    margin-bottom: 30px;
}

/* Select box */
label {
    font-size: 18px !important;
    color: #ffcc70 !important;
    font-weight: bold;
}

/* Button */
.stButton>button {
    background: linear-gradient(45deg, #ff416c, #ff4b2b);
    color: white;
    border-radius: 12px;
    height: 3em;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}
.stButton>button:hover {
    transform: scale(1.05);
}

/* Movie Card */
.card {
    background: rgba(255,255,255,0.08);
    border-radius: 15px;
    padding: 10px;
    text-align: center;
    backdrop-filter: blur(12px);
    box-shadow: 0px 6px 20px rgba(0,0,0,0.6);
    transition: 0.3s;
    height: 100%;
}

.card:hover {
    transform: translateY(-10px) scale(1.03);
}

/* Poster */
.poster {
    width: 100%;
    height: 350px;
    object-fit: cover;
    border-radius: 10px;
}

/* Title */
.movie-title {
    font-size: 16px;
    font-weight: bold;
    margin-top: 10px;
}

/* Info */
.info {
    font-size: 14px;
    color: #ddd;
}

/* Trailer Button */
.trailer-btn {
    display: inline-block;
    margin-top: 8px;
    padding: 6px 12px;
    background: #00c6ff;
    color: white;
    border-radius: 8px;
    text-decoration: none;
    font-size: 14px;
    transition: 0.3s;
}
.trailer-btn:hover {
    background: #0072ff;
}

</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.markdown("<div class='title'>🎬 Movie Recommender</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Discover movies like your favorites 🍿</div>", unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    movies = movies.merge(credits, on='title')
    movies = movies[['title','overview','genres','keywords','cast','crew']]
    movies.dropna(inplace=True)

    return movies

movies = load_data()

# =========================
# PROCESS DATA
# =========================
@st.cache_data
def process_data(movies):

    def convert(text):
        return [i['name'] for i in ast.literal_eval(text)]

    def convert_cast(text):
        return [i['name'] for i in ast.literal_eval(text)[:3]]

    def fetch_director(text):
        for i in ast.literal_eval(text):
            if i['job'] == 'Director':
                return [i['name']]
        return []

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    movies['cast'] = movies['cast'].apply(convert_cast)
    movies['crew'] = movies['crew'].apply(fetch_director)

    def collapse(L):
        return [i.replace(" ", "") for i in L]

    for col in ['cast','crew','genres','keywords']:
        movies[col] = movies[col].apply(collapse)

    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

    new_df = movies[['title','tags']].copy()
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())

    return new_df

new_df = process_data(movies)

# =========================
# VECTORIZE
# =========================
@st.cache_data
def vectorize_data(new_df):
    cv = CountVectorizer(max_features=3000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags'])
    return vectors

vectors = vectorize_data(new_df)

# =========================
# FETCH MOVIE DETAILS
# =========================
def fetch_movie(movie):
    url = f"http://www.omdbapi.com/?apikey={API_KEY}&t={movie}"
    data = requests.get(url).json()

    if data['Response'] == 'True':
        return {
            "poster": data['Poster'],
            "year": data['Year'],
            "rating": data['imdbRating']
        }
    else:
        return {
            "poster": "https://via.placeholder.com/300x450?text=No+Image",
            "year": "N/A",
            "rating": "N/A"
        }

# =========================
# TRAILER FUNCTION
# =========================
def get_trailer_url(movie):
    query = movie.replace(" ", "+")
    return f"https://www.youtube.com/results?search_query={query}+trailer"

# =========================
# RECOMMEND FUNCTION
# =========================
def recommend(movie):
    movie = movie.lower()
    new_df['title_lower'] = new_df['title'].str.lower()

    index = new_df[new_df['title_lower'] == movie].index[0]

    distances = cosine_similarity(vectors[index], vectors).flatten()

    movies_list = sorted(list(enumerate(distances)),
                         reverse=True,
                         key=lambda x: x[1])[1:6]

    names, posters, years, ratings = [], [], [], []

    for i in movies_list:
        title = new_df.iloc[i[0]].title
        details = fetch_movie(title)

        names.append(title)
        posters.append(details['poster'])
        years.append(details['year'])
        ratings.append(details['rating'])

    return names, posters, years, ratings

# =========================
# UI INPUT
# =========================
movie_list = new_df['title'].values
selected_movie = st.selectbox("🎥 Choose a movie:", movie_list)

# =========================
# OUTPUT
# =========================
if st.button("🚀 Recommend Movies"):
    names, posters, years, ratings = recommend(selected_movie)

    st.markdown("## 🎯 Recommended Movies")

    cols = st.columns(5)

    for i in range(5):
        with cols[i]:
            trailer_url = get_trailer_url(names[i])

            st.markdown(f"""
            <div class="card">
                <img class="poster" src="{posters[i]}">
                <div class="movie-title">{names[i]}</div>
                <div class="info">📅 {years[i]}</div>
                <div class="info">⭐ {ratings[i]}</div>
                <a class="trailer-btn" href="{trailer_url}" target="_blank">▶ Trailer</a>
            </div>
            """, unsafe_allow_html=True)
