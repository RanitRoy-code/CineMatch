from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy import sparse
import joblib

PROJECT_DIR = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_DIR / "dataset" / "processed" / "movie_features.csv"
MATRIX_PATH = PROJECT_DIR / "models" / "movie_tfidf_matrix.npz"
RECOMMENDER_PATH = PROJECT_DIR / "models" / "content_recommender.joblib"

movies = pd.read_csv(FEATURES_PATH, low_memory=False)
tfidf_matrix = sparse.load_npz(MATRIX_PATH).tocsr()
recommender = joblib.load(RECOMMENDER_PATH)

if len(movies) != tfidf_matrix.shape[0]:
    raise ValueError("Movie metadata and TF-IDF matrix are misaligned.")

movies = movies.copy()
movies["id"] = movies["id"].astype(str).str.strip()
movies["title"] = movies["title"].fillna("").astype(str).str.strip()
for column in ["genres_text", "overview", "director", "cast", "keywords_text", "tagline"]:
    if column not in movies.columns:
        movies[column] = ""
    movies[column] = movies[column].fillna("").astype(str)
if "vote_average" not in movies.columns:
    movies["vote_average"] = np.nan
movies["vote_average"] = pd.to_numeric(movies["vote_average"], errors="coerce")
if "release_year" not in movies.columns:
    movies["release_year"] = pd.NA
movies["release_year"] = pd.to_numeric(movies["release_year"], errors="coerce").astype("Int64")

def _parse_genres(value):
    if pd.isna(value):
        return set()
    return {x.strip().casefold() for x in re.split(r"[,|]", str(value)) if x.strip()}

movies["_genre_set"] = movies["genres_text"].apply(_parse_genres)

def search_movies(query, min_rating=None, top_n=20):
    query = str(query).strip()
    if not query:
        raise ValueError("Enter a movie title or part of a title.")
    result = movies[movies["title"].str.contains(re.escape(query), case=False, na=False)].copy()
    if min_rating is not None:
        result = result[result["vote_average"].notna() & (result["vote_average"] >= float(min_rating))]
    return result.sort_values("vote_average", ascending=False, na_position="last").head(int(top_n)).drop(columns=["_genre_set"], errors="ignore").reset_index(drop=True)

def search_movies_by_genre(genres, min_rating=None, top_n=20, match_mode="all"):
    if isinstance(genres, str):
        requested = [genres.strip().casefold()]
    else:
        requested = [str(g).strip().casefold() for g in genres if str(g).strip()]
    requested = list(dict.fromkeys(g for g in requested if g))
    if not requested:
        raise ValueError("Select at least one genre.")
    if match_mode not in {"all", "any"}:
        raise ValueError("match_mode must be 'all' or 'any'.")
    if match_mode == "all":
        mask = movies["_genre_set"].apply(lambda gs: all(g in gs for g in requested))
    else:
        mask = movies["_genre_set"].apply(lambda gs: any(g in gs for g in requested))
    result = movies[mask].copy()
    if min_rating is not None:
        result = result[result["vote_average"].notna() & (result["vote_average"] >= float(min_rating))]
    return result.sort_values("vote_average", ascending=False, na_position="last").head(int(top_n)).drop(columns=["_genre_set"], errors="ignore").reset_index(drop=True)

def get_movie_details(movie_id):
    matched = movies[movies["id"] == str(movie_id)]
    if matched.empty:
        return None
    return matched.iloc[0].drop(labels=["_genre_set"], errors="ignore").to_dict()

def recommend_similar_movies(movie_title, top_n=10, genre=None, min_rating=None):
    query = str(movie_title).strip()
    if not query:
        raise ValueError("Enter a movie title to find similar movies.")
    exact = movies[movies["title"].str.casefold() == query.casefold()]
    if exact.empty:
        exact = movies[movies["title"].str.contains(re.escape(query), case=False, na=False)]
    if exact.empty:
        return pd.DataFrame()
    movie_index = int(exact.index[0])
    distances, indices = recommender.kneighbors(tfidf_matrix[movie_index], n_neighbors=min(len(movies), max(int(top_n) * 10 + 1, 50)))
    rows = []
    for distance, index in zip(distances[0], indices[0]):
        if index == movie_index:
            continue
        row = movies.iloc[int(index)]
        if row["title"].casefold() == query.casefold():
            continue
        if genre and str(genre).strip().casefold() not in row["_genre_set"]:
            continue
        if min_rating is not None and (pd.isna(row["vote_average"]) or row["vote_average"] < float(min_rating)):
            continue
        item = row.drop(labels=["_genre_set"], errors="ignore").to_dict()
        item["similarity_score"] = float(1.0 - distance)
        rows.append(item)
        if len(rows) >= int(top_n):
            break
    return pd.DataFrame(rows)
