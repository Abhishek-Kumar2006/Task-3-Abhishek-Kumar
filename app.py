"""
India Travel Destination Recommender -- Streamlit App
=======================================================
Same content-based pipeline as india_travel_recommender.py
(TF-IDF + Cosine Similarity), wrapped in a simple web UI.

Run with:
    streamlit run app.py
"""

import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def simple_stem(word: str) -> str:
    """
    Lightweight suffix-stripping stemmer (no external NLP dependency).
    Normalizes plural/singular variants so "temple" and "temples" --
    or "beach" and "beaches" -- map to the same vocabulary token.
    """
    if len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes", "ses")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def stem_tokenizer(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return [simple_stem(t) for t in tokens]

CSV_PATH = "Top_Indian_Places_to_Visit.csv"

# Below this match %, a result is considered "noise" rather than a genuine
# content match -- we still show it, but flag it instead of pretending
# it's a real recommendation.
MIN_CONFIDENT_MATCH = 15.0


# ----------------------------------------------------------------------
# Recommender engine (cached so it only loads/vectorizes once per session)
# ----------------------------------------------------------------------
@st.cache_resource
def load_engine(csv_path: str):
    df = pd.read_csv(csv_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    text_cols = ["Zone", "State", "City", "Name", "Type",
                 "Significance", "Best Time to visit"]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()

    df["tags"] = (
        (df["Type"] + " ") * 2
        + (df["Significance"] + " ") * 2
        + df["Zone"] + " "
        + df["Best Time to visit"]
    ).str.lower()

    vectorizer = TfidfVectorizer(
        tokenizer=stem_tokenizer,
        token_pattern=None,
        ngram_range=(1, 2),
    )
    item_matrix = vectorizer.fit_transform(df["tags"])

    return df.reset_index(drop=True), vectorizer, item_matrix


def recommend(df, vectorizer, item_matrix, interests, top_n=5,
              state=None, max_fee=None, min_rating=None):
    work_df = df.copy()

    if state and state != "All States":
        work_df = work_df[work_df["State"] == state]
    if max_fee is not None:
        work_df = work_df[work_df["Entrance Fee in INR"] <= max_fee]
    if min_rating is not None:
        work_df = work_df[work_df["Google review rating"] >= min_rating]

    if work_df.empty or not interests:
        return work_df

    query_text = " ".join(interests).lower()
    query_vec = vectorizer.transform([query_text])
    subset_matrix = item_matrix[work_df.index]
    scores = cosine_similarity(query_vec, subset_matrix).flatten()

    work_df = work_df.assign(match=(scores * 100).round(1))
    return work_df.sort_values("match", ascending=False).head(top_n)


def trending(df, top_n=5, state=None):
    work_df = df.copy()
    if state and state != "All States":
        work_df = work_df[work_df["State"] == state]
    return (
        work_df.sort_values(
            ["Number of google review in lakhs", "Google review rating"],
            ascending=False,
        ).head(top_n)
    )


# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(page_title="India Travel Recommender", page_icon="🧭", layout="wide")

st.title("🧭 India Travel Destination Recommender")
st.caption("Content-based recommendations powered by TF-IDF + Cosine Similarity, "
           "built on 325 real Indian tourist destinations.")

df, vectorizer, item_matrix = load_engine(CSV_PATH)

# ----------------------------------------------------------------------
# Sidebar: user inputs (the "Ingestion" step)
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Tell me what you like")

    all_types = sorted(df["Type"].unique())
    all_significance = sorted(df["Significance"].unique())

    picked_tags = st.multiselect(
        "Pick interests (type or theme)",
        options=sorted(set(all_types) | set(all_significance)),
        default=["Beach", "Adventure"],
        help="Choose one or more tags -- more tags = a more precise match.",
    )

    free_text = st.text_input(
        "...or add your own keywords (optional)",
        placeholder="e.g. sunset, offbeat, family friendly",
    )

    st.divider()
    st.subheader("Filters")

    state_options = ["All States"] + sorted(df["State"].unique())
    state = st.selectbox("State", state_options)

    max_fee = st.slider("Max entrance fee (INR)", 0, int(df["Entrance Fee in INR"].max()),
                         int(df["Entrance Fee in INR"].max()))

    min_rating = st.slider("Minimum Google rating", 0.0, 5.0, 0.0, step=0.1)

    top_n = st.slider("How many recommendations?", 3, 15, 5)

    search_clicked = st.button("🔍 Find my places", use_container_width=True)

interests = picked_tags + ([free_text] if free_text.strip() else [])

# ----------------------------------------------------------------------
# Main panel: results (the "Output" step)
# ----------------------------------------------------------------------
if not interests:
    st.info("👈 Pick a few interests in the sidebar, or hit search with none "
             "selected to see trending places.")

if search_clicked or interests:
    if interests:
        results = recommend(
            df, vectorizer, item_matrix, interests,
            top_n=top_n, state=state, max_fee=max_fee, min_rating=min_rating,
        )
        header = f"Top {len(results)} matches for: {', '.join(interests)}"
    else:
        results = trending(df, top_n=top_n, state=state)
        header = f"Trending places ({'all states' if state == 'All States' else state})"

    st.subheader(header)

    if results.empty:
        st.warning("No places matched your filters -- try loosening the entrance "
                    "fee or rating filter.")
    else:
        # Flag low-confidence result sets: this almost always means the
        # State/fee/rating filters excluded the places that actually fit
        # the chosen interests, not that the interests are unrecognized.
        if "match" in results.columns and results["match"].max() < MIN_CONFIDENT_MATCH:
            unfiltered = recommend(df, vectorizer, item_matrix, interests, top_n=1)
            best_elsewhere = ""
            if not unfiltered.empty and unfiltered.iloc[0]["match"] >= MIN_CONFIDENT_MATCH:
                best_elsewhere = (
                    f" For example, **{unfiltered.iloc[0]['Name']}** "
                    f"({unfiltered.iloc[0]['State']}) is a "
                    f"{unfiltered.iloc[0]['match']}% match, but your filters exclude it."
                )
            st.warning(
                f"None of these are strong matches for **{', '.join(interests)}** "
                f"under your current filters -- treat the list below as "
                f"'closest available' rather than a real recommendation."
                f"{best_elsewhere} Try setting State to 'All States', or "
                f"loosening the fee/rating sliders.",
                icon="⚠️",
            )

        for _, row in results.iterrows():
            with st.container(border=True):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"### {row['Name']}")
                    st.markdown(f"📍 {row['City']}, {row['State']}  |  "
                                f"🏷️ {row['Type']} · {row['Significance']}")
                    st.markdown(f"⭐ {row['Google review rating']}/5  |  "
                                f"💰 ₹{row['Entrance Fee in INR']}  |  "
                                f"🕒 {row['time needed to visit in hrs']} hrs  |  "
                                f"🕐 Best time: {row['Best Time to visit']}")
                with col2:
                    if "match" in row:
                        st.metric("Match", f"{row['match']}%")
                    else:
                        st.metric("Reviews", f"{row['Number of google review in lakhs']}L")

st.divider()
st.caption("Built with a content-based filtering pipeline: "
           "TF-IDF vectorization of Type + Significance tags, "
           "then Cosine Similarity ranking against your stated interests.")
