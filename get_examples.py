import joblib
import pandas as pd
import numpy as np

def predict_examples():
    # Load the vectorizer and model
    model_path = "models/fake_news_model.pkl"
    vectorizer_path = "models/tfidf_vectorizer.pkl"
    try:
        classifier = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
    except Exception as e:
        print(f"Error loading model/vectorizer: {e}")
        return

    print(f"Model classes: {classifier.classes_}")

    # Load more data to find correct predictions
    try:
        true_df = pd.read_csv("data/True.csv", nrows=100, on_bad_lines='skip')
        fake_df = pd.read_csv("data/Fake.csv", nrows=100, on_bad_lines='skip')
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    def find_examples(df, target_label, label_name):
        df["combined"] = df["title"].astype(str) + " " + df["text"].astype(str)
        texts = df["combined"].tolist()
        X = vectorizer.transform(texts)
        predictions = classifier.predict(X)
        
        found = []
        for i, pred in enumerate(predictions):
            if pred == target_label:
                found.append((texts[i], pred))
            if len(found) == 2:
                break
        
        print(f"=== {label_name} Predictions ===")
        for i, (text, pred) in enumerate(found):
            print(f"--- {label_name} Example {i+1} ---")
            print(f"Content (First 200 chars): {text[:200]}...")
            print(f"True Label: {label_name}")
            print(f"Predicted Label: {'Real' if pred == 1 else 'Fake'}")
            print()

    find_examples(true_df, 1, "Real")
    find_examples(fake_df, 0, "Fake")

if __name__ == "__main__":
    predict_examples()
