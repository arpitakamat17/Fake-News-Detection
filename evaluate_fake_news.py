import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import joblib


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray
    y: np.ndarray


def _load_reuters_fake_news(true_csv: str, fake_csv: str) -> Dataset:
    true_df = pd.read_csv(true_csv)
    fake_df = pd.read_csv(fake_csv)

    # Common columns: title,text,subject,date
    for df in (true_df, fake_df):
        for col in ("title", "text"):
            if col not in df.columns:
                raise ValueError(f"Expected column '{col}' in {df.columns}")
        df["title"] = df["title"].fillna("")
        df["text"] = df["text"].fillna("")

    true_df["label"] = 1  # Real
    fake_df["label"] = 0  # Fake

    df = pd.concat([true_df, fake_df], ignore_index=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Combine title + text (the notebook does this too)
    X = (df["title"].astype(str) + " " + df["text"].astype(str)).to_numpy()
    y = df["label"].to_numpy()
    return Dataset(X=X, y=y)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Fake News classifiers with proper CV + holdout (tuned strong baselines)."
    )
    parser.add_argument("--true_csv", default="data/True.csv")
    parser.add_argument("--fake_csv", default="data/Fake.csv")
    parser.add_argument("--model", choices=["linearsvc", "logreg"], default="linearsvc")
    parser.add_argument("--analyzer", choices=["word", "char_wb"], default="word")
    parser.add_argument("--max_features", type=int, default=100000)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", default="models/fake_news_model.pkl")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    true_csv = str((base_dir / args.true_csv).resolve()) if not Path(args.true_csv).is_absolute() else args.true_csv
    fake_csv = str((base_dir / args.fake_csv).resolve()) if not Path(args.fake_csv).is_absolute() else args.fake_csv
    save_path = str((base_dir / args.save_path).resolve()) if not Path(args.save_path).is_absolute() else args.save_path

    data = _load_reuters_fake_news(true_csv, fake_csv)
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=args.test_size, random_state=args.seed, stratify=data.y
    )

    if args.analyzer == "word":
        vectorizer = TfidfVectorizer(
            max_features=args.max_features,
            analyzer="word",
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
            max_df=0.9,
            sublinear_tf=True,
            strip_accents="unicode",
        )
    else:
        # Character n-grams are often very strong for fake-news / spam style signals
        vectorizer = TfidfVectorizer(
            max_features=args.max_features,
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
        )

    if args.model == "linearsvc":
        base_clf = LinearSVC()
        param_grid = {"clf__C": [0.5, 1.0, 2.0, 4.0]}
    else:
        base_clf = LogisticRegression(max_iter=4000, n_jobs=-1)
        param_grid = {"clf__C": [0.5, 1.0, 2.0, 4.0], "clf__class_weight": [None, "balanced"]}

    pipe = Pipeline([("tfidf", vectorizer), ("clf", base_clf)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    # Tune on training set only (to improve accuracy robustly)
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    gs.fit(X_train, y_train)
    best_pipe = gs.best_estimator_

    cv_acc = cross_val_score(best_pipe, X_train, y_train, cv=cv, scoring="accuracy").mean()
    cv_f1 = cross_val_score(best_pipe, X_train, y_train, cv=cv, scoring="f1").mean()

    best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=" * 72)
    print("FAKE NEWS EVALUATION (holdout + 5-fold CV on train)")
    print("=" * 72)
    print(f"Model           : {args.model}")
    print(f"Analyzer        : {args.analyzer}")
    print(f"Best params     : {gs.best_params_}")
    print(f"Train size      : {len(X_train)}")
    print(f"Test size       : {len(X_test)}")
    print(f"CV accuracy     : {cv_acc:.4f}")
    print(f"CV F1 (binary)  : {cv_f1:.4f}")
    print(f"Holdout accuracy: {acc:.4f}")
    print(f"Holdout F1      : {f1:.4f}")
    print()
    print("Confusion matrix (rows=true, cols=pred; label 0=Fake, 1=Real):")
    print(confusion_matrix(y_test, y_pred))
    print()
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

    joblib.dump(best_pipe, save_path)
    print(f"\nSaved model pipeline to: {save_path}")


if __name__ == "__main__":
    main()

