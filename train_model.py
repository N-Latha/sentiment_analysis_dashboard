import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

base = Path(__file__).parent

# paths
data_path = base / "dataset" / "Dataset-SA.csv"
model_path = base / "model" / "sentiment_model.pkl"
vectorizer_path = base / "model" / "vectorizer.pkl"

# load and normalize dataset
print(f"Loading dataset from {data_path}")
df = pd.read_csv(data_path)
df.columns = df.columns.str.lower()

# select text column & validate
if "summary" in df.columns:
    text_col = "summary"
elif "review" in df.columns:
    text_col = "review"
else:
    raise KeyError("Dataset must contain either 'summary' or 'review' column")

if "sentiment" not in df.columns:
    raise KeyError("Dataset missing 'sentiment' column")

# drop missing values
df = df.dropna(subset=[text_col, "sentiment"])

# map sentiment
print("Mapping sentiment values to numbers")
df["sentiment"] = df["sentiment"].str.lower().map({
    "positive": 1,
    "negative": 0,
    "neutral": 2,
})

X = df[text_col]
y = df["sentiment"]

# vectorize text
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_vector = vectorizer.fit_transform(X)

# train
print("Training model...")
model = LogisticRegression(max_iter=200)
model.fit(X_vector, y)

# save
model_path.parent.mkdir(exist_ok=True)
joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)

print(f"Model trained and saved successfully using column '{text_col}'")
