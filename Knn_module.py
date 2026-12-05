import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


DATASET_PATH = "Watera.csv"

FEATURES = [
    'ph',
    'hardness',
    'tds',
    'chlorine',
    'sulfate',
    'conductivity',
    'organic_carbon',
    'trihalomethanes',
    'turbidity'
]

TARGET = 'potability'


def load_data():

    data = pd.read_csv(DATASET_PATH)

    data.columns = data.columns.str.strip().str.lower()

    data = data.drop_duplicates()

    X = data[FEATURES]
    y = data[TARGET]

    return X, y


def prepare_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def train_knn(X_train, y_train):

    results = {}

    for k in [3, 7]:

        model = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=k))
        ])

        model.fit(X_train, y_train)

        results[k] = model

    return results


def evaluate_model(model, X_test, y_test, k):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print(f"\nKNN Evaluation for k = {k}")
    print("--------------------------------")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Potable", "Potable"]
    )

    display.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - KNN k={k}")
    plt.tight_layout()
    plt.show()

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }


def compare_models(results, X_test, y_test):

    comparison = {}

    for k, model in results.items():

        predictions = model.predict(X_test)

        comparison[f"KNN (k={k})"] = {
            "Accuracy": accuracy_score(y_test, predictions),

            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),

            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),

            "F1-Score": f1_score(
                y_test, predictions, zero_division=0
            )
        }

    comparison_df = pd.DataFrame(comparison)

    print("\n========== MODEL COMPARISON ==========")
    print(comparison_df.round(4))

    comparison_df.plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("KNN Performance Comparison")
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metrics")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    return comparison_df


def predict_water_sample(model):

    print("\nEnter Water Sample Details")
    print("--------------------------------")

    sample = []

    for feature in FEATURES:

        value = float(input(f"Enter {feature}: "))

        sample.append(value)

    sample = pd.DataFrame(
        [sample],
        columns=FEATURES
    )

    prediction = model.predict(sample)[0]

    print("\n========== PREDICTION ==========")

    if prediction == 1:

        print("Potable - Predicted as suitable for drinking.")

    else:

        print("Not Potable - Predicted as unsuitable for drinking.")

    return prediction


def main():

    print("================================")
    print(" WATER POTABILITY PREDICTION")
    print("       KNN MODULE")
    print("================================")

    X, y = load_data()

    print("\nDataset loaded successfully.")
    print("Total samples:", len(X))
    print("Total features:", len(FEATURES))

    X_train, X_test, y_train, y_test = prepare_data(X, y)

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    results = train_knn(X_train, y_train)

    metrics = {}

    for k, model in results.items():

        metrics[k] = evaluate_model(
            model, X_test, y_test, k
        )

    comparison_df = compare_models(
        results, X_test, y_test
    )

    best_k = max(
        metrics,
        key=lambda k: metrics[k]["F1-Score"]
    )

    print(f"\nBest model based on F1-score: k={best_k}")

    while True:

        print("\n========== KNN MENU ==========")
        print("1. View k=3 Results")
        print("2. View k=7 Results")
        print("3. Compare Both Models")
        print("4. Predict New Water Sample")
        print("5. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":

            evaluate_model(
                results[3], X_test, y_test, 3
            )

        elif choice == "2":

            evaluate_model(
                results[7], X_test, y_test, 7
            )

        elif choice == "3":

            compare_models(
                results, X_test, y_test
            )

        elif choice == "4":

            predict_water_sample(results[best_k])

        elif choice == "5":

            print("\nExiting KNN Module.")
            break

        else:

            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    main()