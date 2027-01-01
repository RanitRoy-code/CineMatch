
import os
import re
import requests
import streamlit as st
import pandas as pd

from src.recommender import (
    movies,
    search_movies_by_genre,
    get_available_genres
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Reelvibe",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------------------------
# TMDB CONFIGURATION
# --------------------------------------------------

TMDB_TOKEN = os.getenv("TMDB_BEARER_TOKEN", "")

if not TMDB_TOKEN:
    try:
        TMDB_TOKEN = st.secrets.get("TMDB_BEARER_TOKEN", "")
    except Exception:
        TMDB_TOKEN = ""

TMDB_IMAGE = "https://image.tmdb.org/t/p/w500"


def tmdb_headers():
    return {
        "Authorization": f"Bearer {TMDB_TOKEN}",
        "accept": "application/json"
    }


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.hero {
    padding: 30px;
    border-radius: 15px;
    background: linear-gradient(120deg, #171f35, #293c60);
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    color: white;
}

.hero p {
    color: #d1d5db;
    font-size: 17px;
}

.movie-title {
    font-size: 17px;
    font-weight: bold;
    margin-top: 8px;
    min-height: 42px;
}

.movie-info {
    color: #aab4c3;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# POSTER FUNCTION
# --------------------------------------------------

def get_poster(row):

    poster_path = row.get("poster_path", "")

    if pd.isna(poster_path):
        return None

    poster_path = str(poster_path).strip()

    if not poster_path or poster_path.lower() == "nan":
        return None

    if poster_path.startswith("http"):
        return poster_path

    if poster_path.startswith("/"):
        return TMDB_IMAGE + poster_path

    return None


# --------------------------------------------------
# TRAILER FUNCTION
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def get_trailer(movie_id):
    """Return the best available YouTube video key for a TMDB movie ID."""

    if not TMDB_TOKEN or movie_id is None or pd.isna(movie_id):
        return None

    try:
        numeric_id = int(float(movie_id))

        if numeric_id <= 0:
            return None

        url = f"https://api.themoviedb.org/3/movie/{numeric_id}/videos"
        videos = []

        # First try English videos, then TMDB default-language results.
        for params in ({"language": "en-US"}, {}):
            response = requests.get(
                url,
                headers=tmdb_headers(),
                params=params,
                timeout=20
            )

            response.raise_for_status()
            videos = response.json().get("results", [])

            if videos:
                break

        youtube_videos = [
            video for video in videos
            if video.get("site", "").lower() == "youtube"
            and video.get("key")
        ]

        if not youtube_videos:
            return None

        def trailer_priority(video):

            video_type = (video.get("type") or "").lower()

            type_priority = {
                "trailer": 0,
                "teaser": 1,
                "clip": 2,
                "featurette": 3
            }.get(video_type, 4)

            official_priority = 0 if video.get("official") else 1

            return (type_priority, official_priority)

        youtube_videos.sort(key=trailer_priority)

        return youtube_videos[0]["key"]

    except (
        requests.RequestException,
        ValueError,
        TypeError,
        OverflowError
    ):
        return None


# --------------------------------------------------
# LARGE TRAILER DIALOG
# --------------------------------------------------

@st.dialog("🎬 Watch trailer", width="large")
def show_trailer_dialog(video_key, movie_title="Movie Trailer"):
    """Play a movie trailer in a large dialog without leaving Reelvibe."""

    if not video_key:
        st.info("No trailer available.")
        return

    st.markdown(f"### {movie_title}")

    trailer_html = f"""
    <div style="
        width: 100%;
        aspect-ratio: 16 / 9;
        position: relative;
        overflow: hidden;
        border-radius: 14px;
        background: #000;
    ">
        <iframe
            src="https://www.youtube-nocookie.com/embed/{video_key}?rel=0"
            title="Movie Trailer"
            style="
                position: absolute;
                inset: 0;
                width: 100%;
                height: 100%;
                border: 0;
            "
            allow="accelerometer; autoplay; clipboard-write;
                   encrypted-media; gyroscope; picture-in-picture;
                   web-share"
            allowfullscreen>
        </iframe>
    </div>
    """

    # The component height is kept close to the 16:9 player height.
    # This avoids the large blank area below the video.
    st.components.v1.html(
        trailer_html,
        height=520,
        scrolling=False
    )


# --------------------------------------------------
# SEARCH TMDB DIRECTLY (MOVIES OUTSIDE OUR DATASET)
# --------------------------------------------------

@st.cache_data(ttl=1800, show_spinner=False)
def search_tmdb_movies(query):

    if not TMDB_TOKEN or not query.strip():
        return []

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            headers=tmdb_headers(),
            params={
                "query": query.strip(),
                "include_adult": "false",
                "language": "en-US",
                "page": 1
            },
            timeout=15
        )

        response.raise_for_status()

        return response.json().get("results", [])

    except requests.RequestException:
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def get_tmdb_movie_details(movie_id):

    if not TMDB_TOKEN or not movie_id:
        return None

    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{int(movie_id)}",
            headers=tmdb_headers(),
            params={"language": "en-US"},
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except (
        requests.RequestException,
        ValueError,
        TypeError
    ):
        return None


# --------------------------------------------------
# MOVIE CARD
# --------------------------------------------------

def render_movies(frame, columns_count=4):

    if frame.empty:
        st.warning("No movies found. Try different filters.")
        return

    columns = st.columns(columns_count)

    for index, (_, row) in enumerate(frame.iterrows()):

        with columns[index % columns_count]:

            poster = get_poster(row)

            if poster:
                st.image(
                    poster,
                    use_container_width=True
                )
            else:
                st.markdown("🎬 **Poster unavailable**")

            title = str(row.get("title", "Unknown movie"))

            st.markdown(
                f"<div class='movie-title'>{title}</div>",
                unsafe_allow_html=True
            )

            year = row.get("release_year", "")
            rating = row.get("vote_average", None)
            genres = str(row.get("genres_text", ""))

            st.markdown(
                f"<div class='movie-info'>{year} · {genres[:65]}</div>",
                unsafe_allow_html=True
            )

            if pd.notna(rating):
                st.caption(f"⭐ Rating: {rating}/10")

            overview = str(row.get("overview", ""))

            if overview and overview.lower() != "nan":

                with st.expander("Movie details"):

                    st.write(overview)

                    director = row.get("director", "")

                    if director:
                        st.write(f"Director: {director}")

                    cast = row.get("cast", "")

                    if cast:
                        st.write(f"Cast: {cast}")

            movie_id = row.get("id", "")

            if st.button(
                "▶ Watch trailer",
                key=f"local_trailer_{movie_id}_{index}",
                use_container_width=True
            ):

                if not TMDB_TOKEN:
                    st.info(
                        "Configure TMDB_BEARER_TOKEN "
                        "to enable trailer lookup."
                    )
                else:
                    trailer = get_trailer(movie_id)

                    if trailer:
                        show_trailer_dialog(trailer, title)
                    else:
                        st.info(
                            "No YouTube trailer is available "
                            "for this movie on TMDB."
                        )


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🎬 Reelvibe</h1>
    <p>
        Discover movies you love.
        Explore movies by genre and rating.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

all_genres = get_available_genres()

with st.sidebar:

    st.header("🎬 Discover Movies")

    selected_genres = st.multiselect(
        "Select genres",
        options=all_genres
    )

    match_mode = st.radio(
        "Genre matching",
        [
            "Match any selected genre",
            "Match all selected genres"
        ]
    )

    minimum_rating = st.slider(
        "Minimum rating",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.5
    )

    max_results = st.slider(
        "Number of movies",
        min_value=4,
        max_value=40,
        value=20,
        step=4
    )


# --------------------------------------------------
# GENRE FILTER AND MOVIE EXPLORER
# --------------------------------------------------

st.subheader("Explore Movies")

try:

    if selected_genres:

        filtered = search_movies_by_genre(
            selected_genres,
            min_rating=minimum_rating,
            top_n=max_results,
            match_mode=(
                "all"
                if match_mode == "Match all selected genres"
                else "any"
            )
        )

    else:

        filtered = movies.copy()

        if minimum_rating > 0:

            filtered = filtered[
                filtered["vote_average"].notna()
                & (filtered["vote_average"] >= minimum_rating)
            ]

        filtered = filtered.head(max_results)

    st.caption(f"{len(filtered)} movies found")

    render_movies(filtered, columns_count=4)

except ValueError as error:
    st.error(str(error))


# --------------------------------------------------
# UNIFIED MOVIE SEARCH: LOCAL DATASET FIRST, THEN TMDB
# --------------------------------------------------

st.divider()

st.subheader("Search Movies")

st.caption(
    "Reelvibe checks its local movie collection first. "
    "If the title is not found, it automatically searches TMDB."
)

with st.form("unified_movie_search_form"):

    movie_query = st.text_input(
        "Enter a movie title",
        placeholder="For example: Toy Story, Avatar, Interstellar"
    )

    search_submitted = st.form_submit_button("Search")


if search_submitted:

    query = movie_query.strip()

    if not query:

        st.warning("Please enter a movie title.")

    else:

        # First search the local dataset.
        local_matches = movies[
            movies["title"].fillna("").astype(str).str.contains(
                query,
                case=False,
                regex=False
            )
        ].copy()

        if not local_matches.empty:

            st.success(
                "Movie found in Reelvibe's local dataset."
            )

            st.caption(
                f"Found {len(local_matches)} local match(es). "
                "Showing up to 12."
            )

            render_movies(
                local_matches.head(12),
                columns_count=4
            )

        else:

            st.info(
                "Movie not found in the local dataset. "
                "Searching TMDB..."
            )

            if not TMDB_TOKEN:

                st.error(
                    "TMDB fallback search requires TMDB_BEARER_TOKEN. "
                    "Add it in Render Environment and redeploy."
                )

            else:

                with st.spinner("Searching TMDB..."):

                    tmdb_results = search_tmdb_movies(query)

                if not tmdb_results:

                    st.warning(
                        "No matching movie was found on TMDB either. "
                        "Try another title."
                    )

                else:

                    st.success(
                        "Movie not found locally. "
                        "Here are the TMDB results."
                    )

                    st.caption(
                        f"Found {len(tmdb_results)} TMDB result(s). "
                        "Showing up to 6."
                    )

                    tmdb_columns = st.columns(3)

                    for result_index, result in enumerate(
                        tmdb_results[:6]
                    ):

                        with tmdb_columns[result_index % 3]:

                            tmdb_poster_path = result.get("poster_path")

                            if tmdb_poster_path:

                                st.image(
                                    TMDB_IMAGE + tmdb_poster_path,
                                    use_container_width=True
                                )

                            else:

                                st.markdown(
                                    "🎬 **Poster unavailable**"
                                )

                            tmdb_title = (
                                result.get("title")
                                or result.get("original_title")
                                or "Untitled"
                            )

                            st.markdown(f"**{tmdb_title}**")

                            release_date = (
                                result.get("release_date")
                                or "Release date unknown"
                            )

                            st.caption(
                                f"Release: {release_date} · "
                                f"⭐ {result.get('vote_average', 'N/A')}/10"
                            )

                            with st.expander("Movie details"):

                                details = get_tmdb_movie_details(
                                    result.get("id")
                                )

                                if details:

                                    st.write(
                                        details.get("overview")
                                        or "No overview available."
                                    )

                                    genre_names = [
                                        genre.get("name", "")
                                        for genre in details.get("genres", [])
                                        if genre.get("name")
                                    ]

                                    if genre_names:

                                        st.write(
                                            "**Genres:** "
                                            + ", ".join(genre_names)
                                        )

                                    if details.get("runtime"):

                                        st.write(
                                            f"**Runtime:** "
                                            f"{details['runtime']} minutes"
                                        )

                                    if details.get("tagline"):

                                        st.write(
                                            f"**Tagline:** "
                                            f"{details['tagline']}"
                                        )

                                else:

                                    st.write(
                                        result.get("overview")
                                        or "No overview available."
                                    )

                            if st.button(
                                "▶ Watch trailer",
                                key=f"tmdb_trailer_{result.get('id')}_{result_index}",
                                use_container_width=True
                            ):

                                trailer_key = get_trailer(
                                    result.get("id")
                                )

                                if trailer_key:
                                    show_trailer_dialog(
                                        trailer_key,
                                        tmdb_title
                                    )
                                else:
                                    st.info(
                                        "No YouTube trailer is available "
                                        "for this movie on TMDB."
                                    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Reelvibe | Content-Based Movie Recommendation System"
)
