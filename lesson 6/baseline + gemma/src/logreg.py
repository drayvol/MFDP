import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATA_PATH = "equations_dataset_20000_with_extra_mixed.csv"
MODEL_PATH = "equation_type_logreg.joblib"

HARD_TEST = [
    (r"\sin^2{x}+2\sin{x}-3=0", "ordinary"),
    (r"\cos^2{2x}-3\cos{2x}+2=0", "ordinary"),
    (r"\sin{2x}+\sin{x}=0", "ordinary"),
    (r"\cos\left(x+\frac{\pi}{3}\right)-\sin{x}=0", "ordinary"),
    (r"2\sin{x}\cos{x}-\sin{x}=0", "ordinary"),
    (r"\sin{x}\left(2\cos{x}-1\right)=0", "ordinary"),
    (r"2\sin^2{x}-3\sin{x}+1=0", "ordinary"),
    (r"\log_3\left(\sin{x}+2\right)=1", "mixed"),
    (r"\ln\left(\cos{x}+2\right)=0", "mixed"),
    (r"5^{\sin{x}}=2", "mixed"),
    (r"2^{\cos{2x}+1}-3=0", "mixed"),
    (r"\log_2\left(2\sin{x}+3\right)+\cos{x}=0", "mixed"),
    (r"e^{\sin{x}}-2=0", "mixed"),
    (r"e^{\cos{2x}+1}=3", "mixed"),
    (r"\frac{2\sin^2 x - \sin x}{log_7(\cos x)", "mixed"),
]


def make_logreg():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", lowercase=False)),
        ("logreg", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
    ])


def make_svm():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", lowercase=False)),
        ("svm", LinearSVC(class_weight="balanced", max_iter=2000, random_state=42)),
    ])


def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    print(f"\n{'=' * 40}")
    print(f"Model: {name}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))


def hard_test(model, name):
    print(f"\nManual hard test [{name}]:")
    for eq, true_type in HARD_TEST:
        pred = model.predict([eq])[0]
        if hasattr(model, 'predict_proba'):
            proba = dict(zip(model.classes_, model.predict_proba([eq])[0]))
            status = '✓' if pred == true_type else '✗'
            print(f"{status} pred={pred} proba={proba}\n  {eq}")
        else:
            status = '✓' if pred == true_type else '✗'
            print(f"{status} pred={pred}\n  {eq}")


def main():
    df = pd.read_csv(DATA_PATH)
    X = df["equation"].astype(str)
    y = df["type"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. GridSearch для LogReg
    print("GridSearch LogReg...")
    param_grid_logreg = {
        'tfidf__ngram_range': [(2, 4), (2, 6), (3, 6)],
        'logreg__C': [0.1, 1.0, 5.0, 10.0],
    }
    grid_logreg = GridSearchCV(
        make_logreg(), param_grid_logreg,
        cv=cv, scoring='f1_macro', n_jobs=-1, verbose=1
    )
    grid_logreg.fit(X_train, y_train)
    print("Best params LogReg:", grid_logreg.best_params_)
    print("Best CV score LogReg:", grid_logreg.best_score_)
    evaluate(grid_logreg, X_test, y_test, "LogReg (best)")
    hard_test(grid_logreg, "LogReg")

    # 2. GridSearch для SVM
    print("\nGridSearch SVM...")
    param_grid_svm = {
        'tfidf__ngram_range': [(2, 4), (2, 6), (3, 6)],
        'svm__C': [0.1, 1.0, 5.0, 10.0],
    }
    grid_svm = GridSearchCV(
        make_svm(), param_grid_svm,
        cv=cv, scoring='f1_macro', n_jobs=-1, verbose=1
    )
    grid_svm.fit(X_train, y_train)
    print("Best params SVM:", grid_svm.best_params_)
    print("Best CV score SVM:", grid_svm.best_score_)
    evaluate(grid_svm, X_test, y_test, "SVM (best)")
    hard_test(grid_svm, "SVM")

    # 3. Сохраняем лучшую модель
    best_model = grid_logreg if grid_logreg.best_score_ >= grid_svm.best_score_ else grid_svm
    best_name = "LogReg" if grid_logreg.best_score_ >= grid_svm.best_score_ else "SVM"

    best_model.best_estimator_.fit(X, y)
    joblib.dump(best_model.best_estimator_, MODEL_PATH)
    print(f"\nСохранена лучшая модель ({best_name}) → {MODEL_PATH}")


if __name__ == "__main__":
    main()