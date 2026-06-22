import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv(
    "app/skincare_products_clean.csv"
)

# =====================================
# CREATE FEATURE COLUMN
# =====================================

df['combined_features'] = (
    df['clean_ingreds'].fillna('') + " " +
    df['main_active'].fillna('') + " " +
    df['skin_type'].fillna('') + " " +
    df['product_type'].fillna('')
)

# =====================================
# TFIDF
# =====================================

tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(
    df['combined_features']
)

# =====================================
# COSINE SIMILARITY
# =====================================

cosine_sim = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

# =====================================
# SAVE MODELS
# =====================================

pickle.dump(
    cosine_sim,
    open("models/cosine_sim.pkl", "wb")
)

pickle.dump(
    tfidf,
    open("models/tfidf.pkl", "wb")
)

pickle.dump(
    df,
    open("models/products.pkl", "wb")
)

print("Models saved successfully")