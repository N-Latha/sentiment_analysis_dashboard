from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
from pathlib import Path

base = Path(__file__).parent

# file paths
data_path = base / "dataset" / "Dataset-SA.csv"
model_path = base / "model" / "sentiment_model.pkl"
vectorizer_path = base / "model" / "vectorizer.pkl"

# load dataset and normalize columns
df = pd.read_csv(data_path)
df.columns = df.columns.str.lower()

# choose text column (summary preferred)
text_col = "summary" if "summary" in df.columns else "review"
# drop any rows missing the key fields
[df.dropna(subset=["product_name", text_col], inplace=True)]

# load trained model & vectorizer
model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

app = Flask(__name__)

@app.route("/")
def home():
    products = sorted(df["product_name"].dropna().unique())
    return render_template("index.html", products=products)

@app.route("/analyze", methods=["POST"])
def analyze():
    product = request.form.get("product", "").strip()
    if not product:
        return jsonify({"error": "No product selected"}), 400

    product_reviews = df[df["product_name"].str.lower() == product.lower()]
    if product_reviews.empty:
        # no matching product, return zeros
        return jsonify({"positive": 0, "negative": 0, "neutral": 0})

    positive = negative = neutral = 0
    for text in product_reviews[text_col].dropna():
        vector = vectorizer.transform([text])
        pred = model.predict(vector)[0]
        if pred == 1:
            positive += 1
        elif pred == 0:
            negative += 1
        else:
            neutral += 1

    return jsonify({"positive": positive, "negative": negative, "neutral": neutral})

if __name__ == "__main__":
    app.run(debug=True)
