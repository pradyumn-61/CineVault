import streamlit as st
import pandas as pd
from src.recommender import CineVaultRecommender
from src.data_loader import load_movielens

st.set_page_config(page_title="CineVault", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.stApp {background: #0b1020; color: #f3f4f6;}
[data-testid="stSidebar"] {background: #111827;}
.movie-card {background:#151e32; border:1px solid #273449; padding:14px; border-radius:12px; margin-bottom:10px;}
.small-muted {color:#9ca3af; font-size:0.85rem;}
h1,h2,h3 {color:#f8fafc;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training CineVault models...")
def get_engine():
    movies, ratings, users = load_movielens()
    engine = CineVaultRecommender(movies, ratings, users)
    engine.fit()
    return engine

st.title("🎬 CineVault")
st.caption("Discover your next favourite movie with machine learning.")
st.sidebar.title("CineVault")
st.sidebar.write("Movie recommendation system")
st.sidebar.markdown("---")

try:
    engine = get_engine()
except FileNotFoundError:
    st.error("MovieLens 1M dataset not found.")
    st.markdown("""
    **First-time setup**
    1. Open a terminal in the CineVault project folder.
    2. Run `python download_dataset.py`.
    3. Run `streamlit run app.py` again.

    The download script retrieves the official MovieLens 1M archive and extracts the required files into `data/ml-1m/`.
    """)
    st.stop()
except Exception as exc:
    st.exception(exc)
    st.stop()

page = st.sidebar.radio("Navigate", ["Discover", "For You", "Explore Clusters", "About"])
if page == "Discover":
    st.header("Find movies similar to a favourite")
    titles = engine.movies["title"].dropna().sort_values().tolist()
    selected = st.selectbox("Choose a movie", titles)
    count = st.slider("Number of recommendations", 5, 15, 10)
    if st.button("Recommend movies", type="primary"):
        results = engine.recommend_similar(selected, count)
        st.subheader(f"Because you selected: {selected}")
        if results.empty:
            st.info("No recommendations were found for this movie.")
        else:
            for _, row in results.iterrows():
                st.markdown(f"""<div class="movie-card"><b>{row['title']}</b><br>
                <span class="small-muted">{row['genres']} · Cluster {row['cluster']}</span><br>
                Similarity score: {row['similarity']:.3f} · Average rating: {row['average_rating']:.2f}/5
                </div>""", unsafe_allow_html=True)

elif page == "For You":
    st.header("Personalized recommendations")
    st.write("Choose a MovieLens user ID. CineVault estimates ratings using Linear Regression and recommends highly rated unseen movies.")
    user_ids = sorted(engine.users["user_id"].unique().tolist())
    chosen_user = st.selectbox("MovieLens user ID", user_ids, index=0)
    count = st.slider("Number of recommendations", 5, 20, 10, key="personal_count")
    if st.button("Build my recommendations", type="primary"):
        results = engine.recommend_for_user(int(chosen_user), count)
        profile = engine.users.loc[engine.users.user_id == int(chosen_user)].iloc[0]
        st.caption(f"Profile: age {int(profile.age)}, gender {profile.gender}, occupation code {int(profile.occupation)}")
        if results.empty:
            st.info("No unseen movies available for this user.")
        else:
            for _, row in results.iterrows():
                st.markdown(f"""<div class="movie-card"><b>{row['title']}</b><br>
                <span class="small-muted">{row['genres']}</span><br>
                Predicted rating: {row['predicted_rating']:.2f}/5 · Average rating: {row['average_rating']:.2f}/5
                </div>""", unsafe_allow_html=True)

elif page == "Explore Clusters":
    st.header("Movie groups discovered by K-means")
    st.write("K-means groups movies using their genre vectors. These clusters are descriptive groups, not guaranteed quality rankings.")
    cluster_ids = sorted(engine.movies["cluster"].unique().tolist())
    chosen_cluster = st.selectbox("Select a cluster", cluster_ids)
    cluster_movies = engine.movies[engine.movies.cluster == chosen_cluster].copy()
    cluster_movies = cluster_movies.sort_values(["average_rating", "rating_count"], ascending=False).head(30)
    st.caption(f"{len(engine.movies[engine.movies.cluster == chosen_cluster])} movies belong to this cluster.")
    st.dataframe(cluster_movies[["title", "genres", "average_rating", "rating_count"]], use_container_width=True, hide_index=True)

else:
    st.header("About CineVault")
    st.markdown("""
    CineVault is an academic movie recommendation project demonstrating three syllabus-level ML techniques:

    - **K-Nearest Neighbors (KNN):** finds movies with similar genre-feature vectors.
    - **K-means clustering:** groups movies based on their genre vectors.
    - **Linear Regression:** estimates a user's rating using user demographics and movie genres.

    The project uses the MovieLens 1M dataset. Ratings are historical user preferences, not a guarantee of what someone will enjoy.
    """)
    st.subheader("Dataset summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Movies", f"{len(engine.movies):,}")
    c2.metric("Ratings", f"{len(engine.ratings):,}")
    c3.metric("Users", f"{len(engine.users):,}")
    st.subheader("Model notes")
    st.write("KNN and K-means use multi-hot genre features. Linear Regression is trained on observed ratings with a chronological-independent random train/test split in the model evaluation script.")
