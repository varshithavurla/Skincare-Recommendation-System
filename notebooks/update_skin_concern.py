import pandas as pd

# Load dataset
df = pd.read_csv("data/skincare/skincare_products_clean.csv")

def assign_skin_concern(ingredients):

    ingredients = str(ingredients).lower()

    if any(x in ingredients for x in [
        "salicylic",
        "niacinamide",
        "tea tree",
        "zinc"
    ]):
        return "Acne"

    elif any(x in ingredients for x in [
        "vitamin c",
        "alpha arbutin",
        "kojic",
        "tranexamic"
    ]):
        return "Pigmentation"

    elif any(x in ingredients for x in [
        "ceramide",
        "hyaluronic",
        "glycerin",
        "squalane"
    ]):
        return "Dryness"

    elif any(x in ingredients for x in [
        "retinol",
        "peptide"
    ]):
        return "Anti-Aging"

    return "General Care"

# Create/update skin_concern column
df["skin_concern"] = df["clean_ingreds"].apply(assign_skin_concern)

# Save updated dataset
df.to_csv(
    "data/skincare/skincare_products_clean.csv",
    index=False
)

print("Done! Updated skin_concern column.")
print(df["skin_concern"].value_counts())