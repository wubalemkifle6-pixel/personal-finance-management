
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. LOAD THE 1000-ROW DATASET
df = pd.read_csv("personal_finance_1000_training_examples.csv")

# Remove artificial row numbers from descriptions
df["description"] = df["description"].str.replace(
    r" \(.* #\d+\)$", "", regex=True
)

# Remove missing values
df = df.dropna(subset=["description", "category"])

print("Total examples:", len(df))
print("\nExamples per category:")
print(df["category"].value_counts())

# 2. INPUT AND TARGET
X = df["description"].astype(str)
y = df["category"].astype(str)

# 3. SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. CREATE MACHINE LEARNING PIPELINE
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    )
])

# 5. TRAIN
model.fit(X_train, y_train)

print("\nModel training completed!")

# 6. EVALUATE
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# 7. SAVE MODEL
joblib.dump(model, "expense_model.pkl")

print("\nModel saved successfully!")

# 8. TEST NEW DESCRIPTIONS
test_descriptions = [
    "Paying for medicine",
    "Buying vegetables",
    "Paying for a taxi",
    "University tuition payment",
    "Monthly electricity bill",
    "Buying new clothes",
    "Monthly salary payment",
    "Business sales income",
    "Paying monthly house rent",
    "Buying a movie ticket"
]

print("\nAI CATEGORY PREDICTIONS:")

for description in test_descriptions:
    prediction = model.predict([description])[0]
    probabilities = model.predict_proba([description])[0]
    confidence = max(probabilities) * 100

    print(
        f"{description} => {prediction} "
        f"({confidence:.2f}% confidence)"
    )
