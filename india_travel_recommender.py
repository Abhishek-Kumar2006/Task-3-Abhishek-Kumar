"""
India Travel Destination Recommender
=====================================
A content-based recommendation engine built on the same architecture taught
in the DecodeLabs "AI Recommendation Logic" kit:

    INPUT (user preferences) -> PROCESS (TF-IDF + Cosine Similarity) -> OUTPUT (Top-N places)

Pipeline steps (matches the 4-step ranking pipeline from the training deck):
    1. Ingestion   -> capture user interests (min 3 recommended)
    2. Scoring     -> TF-IDF vectorize place "tags" + compute cosine similarity
    3. Sorting     -> rank all places by similarity score, descending
    4. Filtering   -> cut to Top-N, with optional hard filters (state, budget, rating)

Dataset: Top_Indian_Places_to_Visit.csv (325 real Indian tourist destinations)
Columns used as "content features": Type, Significance, Zone, Best Time to visit
"""

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def simple_stem(word: str) -> str:
    """
    Lightweight suffix-stripping stemmer (no external NLP dependency).
    Normalizes plural/singular variants so "temple" and "temples" --
    or "beach" and "beaches" -- map to the same vocabulary token.
    This is the fix for the "language barrier" problem the training
    kit describes: item tags and user queries must share one vocabulary.
    """
    if len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"          # sanctuaries -> sanctuary
    if word.endswith(("ches", "shes", "xes", "zes", "ses")):
        return word[:-2]                # beaches -> beach, buses -> bus
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]                # temples -> temple, forts -> fort
    return word


def stem_tokenizer(text: str) -> list[str]:
    """Tokenize on letters only, then stem every token."""
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return [simple_stem(t) for t in tokens]


class IndiaTravelRecommender:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self._clean()
        self._build_vector_space()

    # ------------------------------------------------------------------
    # STEP 0: Data cleaning / preparing the "shared vocabulary space"
    # ------------------------------------------------------------------
    def _clean(self):
        df = self.df

        # Drop the stray index column Kaggle CSVs often ship with
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        # Normalize whitespace / casing issues (e.g. "All " vs "All")
        text_cols = ["Zone", "State", "City", "Name", "Type",
                     "Significance", "Best Time to visit"]
        for col in text_cols:
            df[col] = df[col].astype(str).str.strip()

        self.df = df.reset_index(drop=True)

    def _build_vector_space(self):
        """
        Build the 'tags' document for every place -- this is the same idea
        as the Python/Cloud/Automation -> [1,0,1] vector mapping in the kit,
        except TfidfVectorizer builds the vocabulary + weights automatically.

        We repeat Type and Significance so they carry a bit more weight than
        the softer Zone/Best-Time context (a cheap manual weighting trick).
        """
        df = self.df
        df["tags"] = (
            (df["Type"] + " ") * 2
            + (df["Significance"] + " ") * 2
            + df["Zone"] + " "
            + df["Best Time to visit"]
        ).str.lower()

        # TF-IDF: exactly the "Upgrading Feature Extraction" step from the deck.
        # A custom stem_tokenizer normalizes plurals/variants ("temple" vs
        # "temples") into the same vocabulary token before ngrams are built,
        # so wording differences no longer tank the similarity score.
        self.vectorizer = TfidfVectorizer(
            tokenizer=stem_tokenizer,
            token_pattern=None,
            ngram_range=(1, 2),
        )
        self.item_matrix = self.vectorizer.fit_transform(df["tags"])

    # ------------------------------------------------------------------
    # STEP 1: Ingestion -> turn user interests into a query vector
    # STEP 2: Scoring    -> cosine similarity against every place
    # STEP 3: Sorting     -> rank descending
    # STEP 4: Filtering   -> Top-N + optional hard constraints
    # ------------------------------------------------------------------
    def recommend(
        self,
        interests: list[str],
        top_n: int = 5,
        state: str | None = None,
        max_entrance_fee: int | None = None,
        min_rating: float | None = None,
    ) -> pd.DataFrame:
        if not interests:
            raise ValueError("Please provide at least one interest/tag.")

        df = self.df.copy()

        # ---- Hard filters first (cheap, cuts search space) ----
        if state:
            df = df[df["State"].str.lower() == state.lower()]
        if max_entrance_fee is not None:
            df = df[df["Entrance Fee in INR"] <= max_entrance_fee]
        if min_rating is not None:
            df = df[df["Google review rating"] >= min_rating]

        if df.empty:
            return df  # nothing survives the filters

        # ---- Scoring: vectorize the user query in the SAME vocabulary ----
        query_text = " ".join(interests).lower()
        query_vec = self.vectorizer.transform([query_text])

        # Cosine similarity between the query and only the filtered subset
        subset_matrix = self.item_matrix[df.index]
        scores = cosine_similarity(query_vec, subset_matrix).flatten()

        df = df.assign(similarity_score=scores)

        # ---- Sorting + Filtering (Top-N) ----
        results = (
            df.sort_values("similarity_score", ascending=False)
            .head(top_n)
            .loc[:, [
                "Name", "City", "State", "Type", "Significance",
                "Google review rating", "Entrance Fee in INR",
                "time needed to visit in hrs", "Best Time to visit",
                "similarity_score",
            ]]
        )
        results["similarity_score"] = (results["similarity_score"] * 100).round(1)
        results = results.rename(columns={"similarity_score": "match_%"})
        return results.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Cold-start fallback: "Trending" bypass from the deck, for a brand
    # new user who hasn't told us anything yet.
    # ------------------------------------------------------------------
    def trending(self, top_n: int = 5, state: str | None = None) -> pd.DataFrame:
        df = self.df.copy()
        if state:
            df = df[df["State"].str.lower() == state.lower()]
        results = (
            df.sort_values(
                ["Number of google review in lakhs", "Google review rating"],
                ascending=False,
            )
            .head(top_n)
            .loc[:, ["Name", "City", "State", "Type", "Significance",
                     "Google review rating", "Number of google review in lakhs"]]
        )
        return results.reset_index(drop=True)


def run_cli(csv_path: str = "Top_Indian_Places_to_Visit.csv"):
    engine = IndiaTravelRecommender(csv_path)

    print("=" * 60)
    print("  INDIA TRAVEL DESTINATION RECOMMENDER")
    print("=" * 60)
    print("Tell me what you're into (comma-separated).")
    print("Examples: beach, adventure, temple, heritage, wildlife, fort\n")

    raw = input("Your interests: ").strip()
    interests = [i.strip() for i in raw.split(",") if i.strip()]

    if not interests:
        print("\nNo interests given -- showing TRENDING places instead:\n")
        print(engine.trending().to_string(index=False))
        return

    state = input("Restrict to a specific state? (press Enter to skip): ").strip() or None
    fee_raw = input("Max entrance fee in INR? (press Enter to skip): ").strip()
    max_fee = int(fee_raw) if fee_raw else None

    results = engine.recommend(interests, top_n=5, state=state, max_entrance_fee=max_fee)

    print("\nTop matches for you:\n")
    if results.empty:
        print("No places matched your filters -- try loosening them.")
    else:
        print(results.to_string(index=False))


if __name__ == "__main__":
    run_cli()
