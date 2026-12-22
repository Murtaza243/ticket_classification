from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline, FeatureUnion

from evaluation import load_split, evaluate

def build_model(alpha):
    """
    Build a TF-IDF word/character pipeline with logistic regression.
    Input:
        alpha: regularization parameter
    Output:
        scikit-learn Pipeline
    """
    return Pipeline([
        ("features", FeatureUnion([
            # whole words and pairs of words
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            # pieces of 3 to 5 letters, which helps with long German words
            ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                           max_features=200_000, sublinear_tf=True)),
        ])),
        ("classifier", LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000)),
    ])


def highest_similarity(test, train):
    """
    Compute maximum TF-IDF cosine similarity of each test ticket to train tickets.
    Input:
        test: tables with text column 
        train: tables with text column
    Output:
        1D numpy array of similarity scores in [0, 1]
    """
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(train["text"])
    a = words.transform(test["text"])
    b = words.transform(train["text"]).T.tocsr()
    parts = [(a[i:i + 500] @ b).max(axis=1).toarray() for i in range(0, a.shape[0], 500)]
    return np.concatenate(parts).ravel()


if __name__ == "__main__":
    train, validation, test = load_split("train"), load_split("validation"), load_split("test")

    # Find the best setting, using only the validation data
    best_model, best_score = None, -1
    for alpha in [0.01, 0.03, 0.1, 0.3]:
        model = build_model(alpha).fit(train["text"], train["department"])
        score = f1_score(validation["department"], model.predict(validation["text"]), average="macro")
        print(f"alpha {alpha}: macro F1 {score:.3f}")
        if score > best_score:
            best_model, best_score = model, score

    # Comparison always guess the most common department
    most_common = train["department"].mode()[0]
    guesses = [most_common] * len(test)
    print(f"Always '{most_common}': accuracy {accuracy_score(test['department'], guesses):.3f}, "
          f"macro F1 {f1_score(test['department'], guesses, average='macro'):.3f}")

    # Final result on the test data
    predicted = best_model.predict(test["text"])
    probabilities = best_model.predict_proba(test["text"])
    evaluate("baseline", test, predicted, probabilities, best_model.classes_)

    # Check for test tickets that are almost the same as a training ticket
    new = highest_similarity(test, train) < 0.8
    print(f"Near-duplicates in the test data: {1 - new.mean():.1%}")
    if new.any():
        score = f1_score(test["department"][new], predicted[new], average="macro")
        print(f"Macro F1 without them: {score:.3f}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_model, "models/baseline.joblib")