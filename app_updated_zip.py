from pathlib import Path
import ast
import pickle
import re
import json
import os
import requests

import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"

# If automatic detection chooses the wrong file, put its path here.
DATA_CSV = "dataset/processed/movie_features.zip"
SIMILARITY_PKL = None

# Set these if your dataset uses unusual column names.
TITLE_COLUMN = None
GENRE_COLUMN = None
POSTER_COLUMN = None
OVERVIEW_COLUMN = None
YEAR_COLUMN = None
TMDB_ID_COLUMN = None  # Optional TMDB numeric movie ID column

# Read the token from Streamlit secrets locally, or environment variables
# when deployed (for example, on Render).
try:
    TMDB_TOKEN = (
        st.secrets.get("TMDB_BEARER_TOKEN", "")
        or os.getenv("TMDB_BEARER_TOKEN", "")
    )
except Exception:
    TMDB_TOKEN = os.getenv("TMDB_BEARER_TOKEN", "")

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# 2. Styling
# ------------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #090d18 0%, #111827 55%, #151126 100%);
        color: #f4f4f5;
    }
    .block-container { padding-top: 1.6rem; max-width: 1450px; }
    .hero {
        padding: 2rem 2.2rem;
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 22px;
        background: linear-gradient(115deg, rgba(124,58,237,.25), rgba(30,41,59,.55));
        margin-bottom: 1.4rem;
    }
    .hero h1 { margin: 0; font-size: 2.55rem; letter-spacing: -.04em; }
    .hero p { color: #cbd5e1; margin: .5rem 0 0 0; }
    .movie-card {
        background: rgba(30,41,59,.72);
        border: 1px solid rgba(255,255,255,.09);
        border-radius: 15px;
        padding: 10px;
        min-height: 100%;
    }
    .movie-title { font-size: 1rem; font-weight: 700; margin: .55rem 0 .2rem; }
    .movie-meta { font-size: .78rem; color: #a5b4c8; }
    .movie-overview { font-size: .82rem; color: #cbd5e1; }
    div[data-testid="stImage"] img { border-radius: 10px; }
    section[data-testid="stSidebar"] {
        background: rgba(10,15,28,.96);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    .small-note { color: #94a3b8; font-size: .85rem; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# 3. Locate and load the dataset
# ------------------------------------------------------------
def find_file(explicit_path, folder, suffixes):
    if explicit_path:
        path = ROOT / explicit_path
        if path.exists():
            return path
        raise FileNotFoundError(f"Configured file does not exist: {path}")

    if not folder.exists():
        return None

    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    if not files:
        return None

    # Prefer filenames that look like the main movie dataset / similarity artifact.
    preferred_words = ("movie", "tmdb", "similarity", "top5", "top_5")
    files.sort(key=lambda p: (
        -sum(word in p.name.lower() for word in preferred_words),
        len(p.parts),
        p.name.lower()
    ))
    return files[0]

def first_matching_column(df, explicit, candidates):
    if explicit and explicit in df.columns:
        return explicit
    lower_map = {str(c).lower().strip(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    # Also allow partial matches for common column labels.
    for c in df.columns:
        cl = str(c).lower()
        if any(candidate.lower() in cl for candidate in candidates):
            return c
    return None

@st.cache_data(show_spinner="Loading movie dataset...")
def load_movies(file_path):
    """Load a CSV, a ZIP archive containing one CSV, or a Parquet file."""
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    if suffix == ".zip":
        # pandas reads the CSV directly from a ZIP archive; no manual extraction needed.
        return pd.read_csv(file_path, compression="zip", low_memory=False)
    return pd.read_csv(file_path, low_memory=False)

csv_path = find_file(DATA_CSV, DATA_DIR, {".csv", ".parquet", ".zip"})
if csv_path is None:
    st.error("No supported movie dataset was found in the `dataset/` folder.")
    st.info(
        "Put movie_features.zip (containing movie_features.csv) inside "
        "dataset/processed/, or update DATA_CSV near the top of app.py."
    )
    st.stop()

try:
    movies = load_movies(str(csv_path))
except Exception as exc:
    st.error(f"Could not read dataset file '{csv_path.name}': {exc}")
    st.info("Check that the ZIP archive contains a valid CSV file.")
    st.stop()

title_col = first_matching_column(
    movies, TITLE_COLUMN,
    ["title", "movie_title", "original_title", "name"]
)
genre_col = first_matching_column(
    movies, GENRE_COLUMN,
    ["genres", "genre", "movie_genres", "type", "category"]
)
poster_col = first_matching_column(
    movies, POSTER_COLUMN,
    ["poster_url", "poster_path", "poster", "image_url", "image", "thumbnail"]
)
overview_col = first_matching_column(
    movies, OVERVIEW_COLUMN,
    ["overview", "description", "plot", "summary", "tagline"]
)
year_col = first_matching_column(
    movies, YEAR_COLUMN,
    ["release_year", "year", "release_date"]
)
tmdb_id_col = first_matching_column(
    movies, TMDB_ID_COLUMN,
    ["tmdb_id", "tmdb_movie_id", "movie_tmdb_id"]
)

if title_col is None:
    st.error("Could not identify the movie title column. Set TITLE_COLUMN in app.py.")
    st.write("Available columns:", list(movies.columns))
    st.stop()

# ------------------------------------------------------------
# 4. Normalize genre values
# ------------------------------------------------------------
def parse_genres(value):
    if pd.isna(value):
        return []
    if isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        text = str(value).strip()
        if not text:
            return []
        # TMDB genre fields may be JSON strings or Python-like lists/dicts.
        parsed = None
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                break
            except Exception:
                pass
        if isinstance(parsed, list):
            raw_items = parsed
        elif isinstance(parsed, dict):
            raw_items = [parsed]
        else:
            raw_items = re.split(r"[,|;/]", text)

    cleaned = []
    for item in raw_items:
        if isinstance(item, dict):
            item = item.get("name") or item.get("genre") or item.get("title") or ""
        item = str(item).strip()
        if item and item.lower() not in {"nan", "none", "null"}:
            cleaned.append(item)
    # Remove duplicates while preserving order.
    return list(dict.fromkeys(cleaned))

movies = movies.copy()
movies["_genres_list"] = movies[genre_col].apply(parse_genres) if genre_col else [[] for _ in range(len(movies))]
movies["_title_text"] = movies[title_col].fillna("").astype(str)

# ------------------------------------------------------------
# 5. Load optional similarity artifact
# ------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_similarity(path_string):
    try:
        with open(path_string, "rb") as file:
            return pickle.load(file)
    except Exception:
        return None

similarity_path = find_file(SIMILARITY_PKL, MODEL_DIR, {".pkl", ".pickle"})
similarity_data = load_similarity(str(similarity_path)) if similarity_path else None

def get_similar_titles(selected_title, data, frame):
    """Supports common dict/list/DataFrame forms of saved top-N similarity data."""
    if data is None:
        return []

    # Common format: {movie_title: [similar_movie_title, ...]}
    if isinstance(data, dict):
        value = data.get(selected_title)
        if value is None:
            # Try case-insensitive key lookup.
            key_map = {str(k).casefold(): k for k in data.keys()}
            actual_key = key_map.get(str(selected_title).casefold())
            if actual_key is not None:
                value = data.get(actual_key)
        if value is not None:
            if isinstance(value, pd.Series):
                return [str(x) for x in value.index.tolist()]
            if isinstance(value, dict):
                return [str(k) for k in value.keys()]
            if isinstance(value, (list, tuple, np.ndarray)):
                result = []
                for item in value:
                    if isinstance(item, (tuple, list)) and item:
                        result.append(str(item[0]))
                    elif isinstance(item, dict):
                        name = item.get("title") or item.get("name")
                        if name:
                            result.append(str(name))
                    else:
                        result.append(str(item))
                return result

    # DataFrame format: rows indexed by movie title and columns are similar titles.
    if isinstance(data, pd.DataFrame):
        if selected_title in data.index:
            return [str(x) for x in data.loc[selected_title].dropna().tolist()]
        if "title" in data.columns.str.lower().tolist():
            title_key = next(c for c in data.columns if str(c).lower() == "title")
            row = data[data[title_key].astype(str).str.casefold() == selected_title.casefold()]
            if not row.empty:
                return [str(x) for x in row.iloc[0].drop(labels=[title_key]).dropna().tolist()]

    # List of rows / records is intentionally not guessed because its schema varies.
    return []

# ------------------------------------------------------------
# 6. TMDB trailer lookup
# ------------------------------------------------------------
def tmdb_headers():
    return {"Authorization": f"Bearer {TMDB_TOKEN}", "accept": "application/json"}

@st.cache_data(ttl=3600, show_spinner=False)
def search_tmdb_movie_id(title):
    """Find a TMDB movie ID by title if the dataset does not contain one."""
    if not TMDB_TOKEN or not title:
        return None
    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            headers=tmdb_headers(),
            params={"query": str(title), "include_adult": "false", "language": "en-US", "page": 1},
            timeout=12,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        if not results:
            return None
        exact = [r for r in results if str(r.get("title", "")).casefold() == str(title).casefold()]
        return (exact[0] if exact else results[0]).get("id")
    except (requests.RequestException, ValueError, TypeError):
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def get_movie_trailer(movie_id):
    """Return the best available YouTube trailer/teaser/clip for a TMDB movie."""
    if not TMDB_TOKEN or movie_id is None:
        return None

    try:
        if pd.isna(movie_id):
            return None

        numeric_id = int(float(movie_id))
        url = f"https://api.themoviedb.org/3/movie/{numeric_id}/videos"

        # English results are preferred; an unfiltered request is the fallback.
        for params in ({"language": "en-US"}, {}):
            response = requests.get(
                url,
                headers=tmdb_headers(),
                params=params,
                timeout=15,
            )
            response.raise_for_status()
            videos = response.json().get("results", [])

            youtube_videos = [
                video for video in videos
                if video.get("site") == "YouTube"
                and video.get("key")
                and video.get("type") in {"Trailer", "Teaser", "Clip"}
            ]

            if youtube_videos:
                # Prefer official trailers, then other trailers, teasers, and clips.
                youtube_videos.sort(
                    key=lambda video: (
                        video.get("type") != "Trailer",
                        not video.get("official", False),
                    )
                )
                return youtube_videos[0]["key"]

        return None

    except (requests.RequestException, ValueError, TypeError, OverflowError) as error:
        print(f"TMDB trailer lookup failed for movie ID {movie_id}: {error}")
        return None

def trailer_id_for_row(row):
    if tmdb_id_col is not None:
        value = row.get(tmdb_id_col)
        if pd.notna(value):
            try:
                return int(float(value))
            except (ValueError, TypeError, OverflowError):
                pass
    return search_tmdb_movie_id(row.get(title_col, ""))

# ------------------------------------------------------------
# 6. Movie card renderer
# ------------------------------------------------------------
def poster_value(row):
    if poster_col is None:
        return None
    value = row.get(poster_col)
    if pd.isna(value):
        return None
    value = str(value).strip()
    if not value:
        return None
    if value.startswith("//"):
        value = "https:" + value
    # TMDB poster paths are sometimes stored as /xyz.jpg.
    if value.startswith("/") and "://" not in value:
        value = "https://image.tmdb.org/t/p/w500" + value
    return value

def display_year(row):
    if year_col is None:
        return ""
    value = row.get(year_col)
    if pd.isna(value):
        return ""
    value = str(value)
    match = re.search(r"(19|20)\d{2}", value)
    return match.group(0) if match else value[:4]

def render_movie_grid(frame, max_items=24):
    if frame.empty:
        st.warning("No movies match the selected filters. Try another genre combination.")
        return

    frame = frame.head(max_items)
    columns = st.columns(4)
    for index, (_, row) in enumerate(frame.iterrows()):
        with columns[index % 4]:
            poster = poster_value(row)
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.markdown(
                    "<div style='height:245px;border-radius:10px;background:#263244;"
                    "display:flex;align-items:center;justify-content:center;color:#94a3b8'>"
                    "🎬 No poster</div>",
                    unsafe_allow_html=True
                )
            st.markdown(f"<div class='movie-title'>{row[title_col]}</div>", unsafe_allow_html=True)
            genres = ", ".join(row["_genres_list"][:3]) or "Genre not available"
            year = display_year(row)
            meta = f"{year} · {genres}" if year else genres
            st.markdown(f"<div class='movie-meta'>{meta}</div>", unsafe_allow_html=True)
            if overview_col:
                overview = str(row.get(overview_col, "") or "")
                if overview and overview.lower() != "nan":
                    st.caption(overview[:150] + ("..." if len(overview) > 150 else ""))

            # Fetch a trailer only when the user opens this panel.
            with st.expander("🎬 Watch trailer", expanded=False):
                if not TMDB_TOKEN:
                    st.info("Add TMDB_BEARER_TOKEN to .streamlit/secrets.toml to enable trailers.")
                else:
                    movie_id = trailer_id_for_row(row)
                    trailer_key = get_movie_trailer(movie_id) if movie_id else None
                    if trailer_key:
                        st.video(f"https://www.youtube.com/watch?v={trailer_key}")
                        st.caption("Video provided by YouTube via TMDB.")
                    else:
                        st.info(
                            "TMDB did not return a YouTube trailer, teaser, or clip "
                            "for this movie."
                        )

# ------------------------------------------------------------
# 7. Header and sidebar filters
# ------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>🎬 CineMatch</h1>
  <p>Find your next movie. Explore by genre, combine movie types, and discover similar titles.</p>
</div>
""", unsafe_allow_html=True)

all_genres = sorted({genre for values in movies["_genres_list"] for genre in values}, key=str.casefold)

with st.sidebar:
    st.header("🔎 Discover movies")
    search_text = st.text_input("Search movie title", placeholder="e.g. Interstellar")
    selected_genres = st.multiselect(
        "Choose movie types / genres",
        options=all_genres,
        placeholder="Select one or more genres"
    )
    genre_match = st.radio(
        "Genre combination",
        ["Match any selected genre", "Match all selected genres"],
        help="ANY: movie has at least one selected genre. ALL: movie has every selected genre."
    )
    st.caption("Example: choose Action and Science Fiction to combine genres.")
    max_results = st.slider("Movies to display", min_value=4, max_value=48, value=20, step=4)

# ------------------------------------------------------------
# 8. Apply search and genre filters
# ------------------------------------------------------------
filtered = movies.copy()

if search_text.strip():
    filtered = filtered[
        filtered["_title_text"].str.contains(search_text.strip(), case=False, na=False, regex=False)
    ]

if selected_genres:
    selected_set = set(selected_genres)
    if genre_match == "Match all selected genres":
        filtered = filtered[filtered["_genres_list"].apply(lambda items: selected_set.issubset(set(items)))]
    else:
        filtered = filtered[filtered["_genres_list"].apply(lambda items: bool(selected_set.intersection(items)))]

st.subheader("Explore movies")
st.markdown(
    f"<div class='small-note'>{len(filtered):,} movie(s) found</div>",
    unsafe_allow_html=True
)
render_movie_grid(filtered, max_results)

# ------------------------------------------------------------
# 9. Similar movie recommendations
# ------------------------------------------------------------
st.divider()
st.subheader("✨ Find movies similar to a movie you like")

movie_titles = sorted(
    movies[title_col].dropna().astype(str).unique().tolist(),
    key=str.casefold
)
selected_movie = st.selectbox(
    "Select a movie",
    options=[""] + movie_titles,
    index=0,
    help="Select a title to see similar recommendations."
)

if selected_movie:
    similar_titles = get_similar_titles(selected_movie, similarity_data, movies)
    if similar_titles:
        normalized = {str(t).casefold(): t for t in similar_titles}
        wanted = set(normalized.keys())
        recommendations = movies[
            movies[title_col].astype(str).str.casefold().isin(wanted)
        ].copy()
        # Preserve the order from the saved similarity list.
        order = {str(t).casefold(): i for i, t in enumerate(similar_titles)}
        recommendations["_order"] = recommendations[title_col].astype(str).str.casefold().map(order)
        recommendations = recommendations.sort_values("_order").drop_duplicates(subset=[title_col])
        st.caption("Recommendations loaded from your saved similarity artifact.")
        render_movie_grid(recommendations, 20)
    else:
        st.info(
            "The saved similarity file was not found or its structure is not recognized. "
            "Showing movies that share genres with the selected title instead."
        )
        selected_row = movies[movies[title_col].astype(str) == selected_movie].head(1)
        if not selected_row.empty:
            chosen_genres = set(selected_row.iloc[0]["_genres_list"])
            fallback = movies[
                (movies[title_col].astype(str) != selected_movie) &
                (movies["_genres_list"].apply(lambda items: bool(chosen_genres.intersection(items))))
            ]
            render_movie_grid(fallback, 20)
