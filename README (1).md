# 🧭 India Travel Destination Recommender

A **content-based recommendation engine** that suggests real Indian tourist destinations based on your stated interests — built with **TF-IDF vectorization** and **Cosine Similarity**, the same core techniques behind production recommendation engines like Netflix and Amazon.

Built as **Project 3 (AI Recommendation Logic)** for the DecodeLabs Artificial Intelligence Industrial Training Kit.

---

## 📸 Screenshot

![India Travel Recommender — Streamlit App](assets/streamlit_app_screenshot.png)

*Searching "Beach, Adventure" returns ranked matches with a live match % score, place details, and sidebar filters for state, entrance fee, and rating.*

---

## ✨ Features

- **Interest-based matching** — pick from 78 place types and 25 significance tags (Temple, Beach, Fort, Wildlife, Adventure, Historical, etc.), or type your own free-text keywords
- **Smart word matching** — a built-in lightweight stemmer normalizes plurals and variants, so searching `"temple"` or `"temples"` returns identical results
- **Live filters** — narrow results by state, max entrance fee, and minimum Google rating
- **Ranked match %** — every recommendation is scored 0–100% by cosine similarity, not just listed arbitrarily
- **Cold-start handling** — searching with no interests falls back to a "Trending" list (ranked by review volume + rating) instead of returning nothing
- **Low-confidence warnings** — if your filters exclude every genuinely good match, the app tells you instead of silently showing irrelevant 0% results
- Two interfaces: a **Streamlit web app** (`app.py`) for demos, and a **CLI script** (`india_travel_recommender.py`) for scripting/testing

---

## 🧠 How It Works

This project follows the **Input → Process → Output (IPO)** architecture and the 4-step ranking pipeline taught in the training kit:

| Step | What Happens |
|---|---|
| **1. Ingestion** | User picks interest tags (and/or types free-text keywords) |
| **2. Vectorization** | Each place's `Type` + `Significance` + `Zone` + `Best Time to visit` is combined into a "tags" document, then converted into a weighted numerical vector using **TF-IDF** (Term Frequency–Inverse Document Frequency) |
| **3. Scoring** | The user's interests are vectorized into the *same* vocabulary space, then **Cosine Similarity** measures the angle between the user vector and every place vector |
| **4. Sorting & Filtering** | Results are ranked by similarity score, hard filters (state/fee/rating) are applied, and the list is trimmed to the Top-N |

**Why Cosine Similarity over Euclidean Distance?** Cosine similarity is invariant to vector magnitude — it only cares about *orientation* (which tags matter), not how many tags a place happens to have. This avoids penalizing places with short vs. long tag lists.

**Why TF-IDF over binary (1/0) tag matching?** Binary vectors treat every tag as equally important. TF-IDF down-weights generic, high-frequency tags and up-weights rare, distinctive ones — so a place tagged "Adventure" (rare) stands out more than one tagged only with common words.

---

## 📊 Dataset

**Source:** [Top Indian Places to Visit (Indian Tourism)](https://www.kaggle.com/datasets/dhrubangtalukdar/top-indian-places-to-visit-indian-tourism) — Kaggle

325 real Indian tourist destinations across 6 zones and 33 states, with the following fields used as content features:

| Column | Example |
|---|---|
| `Type` | Temple, Beach, Fort, Lake, National Park, Waterfall... (78 unique types) |
| `Significance` | Historical, Religious, Adventure, Wildlife, Scenic... (25 unique tags) |
| `Zone` | Northern, Southern, Eastern, Western, Central, North Eastern |
| `Google review rating`, `Entrance Fee in INR`, `time needed to visit in hrs`, `Best Time to visit` | Used for filtering and display |

---

## 🛠️ Tech Stack

- **Python 3**
- **pandas** — data loading and manipulation
- **scikit-learn** — `TfidfVectorizer` + `cosine_similarity`
- **Streamlit** — interactive web UI

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install pandas scikit-learn streamlit
```

### 2. Make sure these files are in the same folder
```
india-travel-recommender/
├── app.py
├── india_travel_recommender.py
├── Top_Indian_Places_to_Visit.csv
└── README.md
```

### 3. Run the web app
```bash
python -m streamlit run app.py
```
This opens the app in your browser at `http://localhost:8501`.

### 4. Or run the CLI version
```bash
python india_travel_recommender.py
```

---

## 💡 Example Queries

| Interests | Filters | Top Result |
|---|---|---|
| `beach, adventure, water sports` | none | Paragliding Site, Bir Billing — **65% match** |
| `temple, historical, religious` | Max fee ₹50 | Shore Temple, Mahabalipuram — **75% match** |
| `wildlife, national park` | State: Kerala | Periyar National Park — **81% match** |
| *(none)* | — | Falls back to Trending: Buddh International Circuit, Gateway of India, Taj Mahal... |

---

## ⚠️ Known Limitations

- **Cold-start for new users** — a brand-new user with zero stated interests has no personalization signal; handled here via the "Trending" fallback (popularity-based), matching the "Bypassing the Cold Start" strategies covered in the training kit.
- **Vocabulary limits** — matching only works well for tags that exist in the dataset's `Type`/`Significance` columns. Free-text keywords outside that vocabulary (e.g. "budget-friendly") won't have anything to match against.
- **No collaborative signal** — this is pure content-based filtering. It doesn't learn from what *other* users liked, only from item attributes.

---

## 🔮 Possible Extensions

- Add a **"similar to this place"** feature — pick one destination, get 5 similar ones via the same similarity engine
- Blend in a lightweight **popularity/rating boost** on top of the pure content score
- Add an **onboarding quiz** to bootstrap new-user profiles instead of requiring manual tag selection
- Deploy publicly via [Streamlit Community Cloud](https://streamlit.io/cloud)

---

## 🙏 Credits

- Dataset: [Kaggle — Top Indian Places to Visit](https://www.kaggle.com/datasets/dhrubangtalukdar/top-indian-places-to-visit-indian-tourism)
- Training framework: DecodeLabs Artificial Intelligence Industrial Training Kit, Project 3 — *AI Recommendation Logic*
