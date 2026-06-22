import streamlit as st
import pandas as pd
import pickle

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="AI Skincare Recommendation System",
    layout="wide"
)

# =========================================
# CUSTOM CSS
# =========================================

st.markdown("""
<style>

.stApp {
    background-color: #f8f9fa;
}

.main-container {
    background-color: white;
    padding: 30px;
    border-radius: 20px;
}

.stButton>button {
    background-color: #ff4b6e;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.product-card {
    background: #ffffff;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 20px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# =========================================
# LOAD DATA
# =========================================
df = pd.read_csv("app/skincare_products_clean.csv")

# =========================================
# CLEAN PRICE
# =========================================

df['price'] = (
    df['price']
    .astype(str)
    .str.replace("₹", "", regex=False)
    .str.replace("$", "", regex=False)
    .str.replace("£", "", regex=False)
)

df['price_numeric'] = pd.to_numeric(
    df['price'],
    errors='coerce'
)

df['price_numeric'] = df['price_numeric'].fillna(0)

# =========================================
# LOAD MODEL FILES
# =========================================

try:
    cosine_sim = pickle.load(
        open("models/cosine_sim.pkl", "rb")
    )
except:
    cosine_sim = None

# =========================================
# TITLE
# =========================================

st.title("✨ AI Skincare Recommendation System")

st.write(
    "Find skincare products tailored to your skin."
)

# =========================================
# FILTERS
# =========================================

st.header("🧴 Select Your Preferences")

col1, col2, col3 = st.columns(3)

with col1:

    selected_concern = st.selectbox(
        "Skin Concern",
        ["All"] + sorted(
            df['skin_concern']
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    )

with col2:

    selected_skin_type = st.selectbox(
        "Skin Type",
        ["All"] + sorted(
            df['skin_type']
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    )

with col3:

    selected_type = st.selectbox(
        "Product Type",
        ["All"] + sorted(
            df['product_type']
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    )

search_query = st.text_input(
    "🔍 Search Product"
)

max_price = st.slider(
    "Maximum Price",
    100,
    5000,
    2000
)

# =========================================
# PRODUCT DISPLAY FUNCTION
# =========================================

def show_product_cards(products):

    for _, row in products.iterrows():

        st.markdown(
            '<div class="product-card">',
            unsafe_allow_html=True
        )

        st.subheader(row['product_name'])

        st.write(f"**Brand:** {row['brand']}")

        st.write(
            f"**Product Type:** {row['product_type']}"
        )

        st.write(
            f"**Skin Type:** {row['skin_type']}"
        )

        st.write(
            f"**Skin Concern:** {row['skin_concern']}"
        )

        if 'main_active' in row:
            st.write(
                f"**Main Active:** {row['main_active']}"
            )

        if 'usage_time' in row:
            st.write(
                f"**Usage Time:** {row['usage_time']}"
            )

        st.write(
            f"**Ingredients:** {row['clean_ingreds']}"
        )

        st.write(
            f"### ₹{row['price_numeric']}"
        )

        if 'product_url' in row:
            st.markdown(
                f"[🔗 View Product]({row['product_url']})"
            )

        st.markdown("</div>",
                    unsafe_allow_html=True)

# =========================================
# RECOMMEND BUTTON
# =========================================

if st.button("Get Recommendations"):

    recommendations = df.copy()

    # =====================================
    # FILTER USING MAIN ACTIVE
    # =====================================

    if selected_concern == "Acne":

        recommendations = recommendations[
            recommendations['main_active']
            .str.contains(
                "Salicylic",
                case=False,
                na=False
            )
        ]

    elif selected_concern == "Anti Aging":

        recommendations = recommendations[
            recommendations['main_active']
            .str.contains(
                "Retinol|Bakuchiol",
                case=False,
                na=False
            )
        ]

    elif selected_concern == "Dryness":

        recommendations = recommendations[
            recommendations['main_active']
            .str.contains(
                "Hyaluronic|Ceramide",
                case=False,
                na=False
            )
        ]

    elif selected_concern == "Pigmentation":

        recommendations = recommendations[
            recommendations['main_active']
            .str.contains(
                "Vitamin C|Alpha Arbutin|Kojic|Tranexamic",
                case=False,
                na=False
            )
        ]

    # =====================================
    # FILTER SKIN TYPE
    # =====================================

    if selected_skin_type != "All":

        recommendations = recommendations[
            recommendations['skin_type']
            .astype(str)
            .str.contains(
                selected_skin_type,
                case=False,
                na=False
            )
        ]

    # =====================================
    # FILTER PRODUCT TYPE
    # =====================================

    if selected_type != "All":

        recommendations = recommendations[
            recommendations['product_type']
            .astype(str)
            .str.contains(
                selected_type,
                case=False,
                na=False
            )
        ]

    # =====================================
    # FILTER PRICE
    # =====================================

    recommendations = recommendations[
        recommendations['price_numeric']
        <= max_price
    ]

    # =====================================
    # SEARCH FILTER
    # =====================================

    if search_query:

        recommendations = recommendations[
            recommendations['product_name']
            .astype(str)
            .str.contains(
                search_query,
                case=False,
                na=False
            )
        ]

    # =====================================
    # PRIORITIZE INDIAN BRANDS
    # =====================================

    if 'is_indian_brand' in recommendations.columns:

        recommendations['priority'] = (
            recommendations['is_indian_brand']
            .astype(str)
            .str.lower()
            .apply(
                lambda x: 0 if x == "yes" else 1
            )
        )

        recommendations = recommendations.sort_values(
            by='priority'
        )

    recommendations = recommendations.drop_duplicates(
        subset=['product_name']
    )

    st.header("🔥 Recommended Products")

    st.write(
        f"Products Found: {len(recommendations)}"
    )

    if recommendations.empty:

        st.warning(
            "No matching products found."
        )

    else:

        show_product_cards(
            recommendations.head(20)
        )

# =========================================
# SIMILAR PRODUCT FINDER
# =========================================

if cosine_sim is not None:

    st.sidebar.header(
        "🔎 Similar Product Finder"
    )

    selected_product = st.sidebar.selectbox(
        "Choose Product",
        df['product_name'].unique()
    )

    def recommend_similar(product_name):

        idx = df[
            df['product_name']
            == product_name
        ].index[0]

        similarity_scores = list(
            enumerate(cosine_sim[idx])
        )

        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )[1:6]

        product_indices = [
            i[0]
            for i in similarity_scores
        ]

        return df.iloc[product_indices]

    if st.sidebar.button(
        "Get Similar Products"
    ):

        st.header(
            "🔍 Similar Products"
        )

        similar = recommend_similar(
            selected_product
        )

        show_product_cards(similar)