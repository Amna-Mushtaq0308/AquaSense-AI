import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
DATASET_PATH = Path(__file__).resolve().parent.parent / "Watera.csv"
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
# 1. Load Dataset
def load_data():
    data = pd.read_csv(DATASET_PATH)
    data.columns = data.columns.str.strip().str.lower()
    data = data.drop_duplicates()
    X = data[FEATURES]
    y = data[TARGET]
    return X, y

# 2. Prepare Training and Testing Data
def prepare_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    return X_train, X_test, y_train, y_test

# 3. Train Neural Network
def train_neural_network(X_train, y_train):
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('neural_network', MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            max_iter=1500,
            random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    return model

# 4. Evaluate Neural Network
def evaluate_model(model, X_test, y_test):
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
    print("\n========== NEURAL NETWORK RESULTS ==========")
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
    plt.title("Neural Network Confusion Matrix")
    plt.tight_layout()
    plt.show()
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }

# 5. Compare KNN and Neural Network
def compare_models(nn_model, X_train, y_train, X_test, y_test):
    knn_models = {}
    for k in [3, 7]:
        knn = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=k))
        ])
        knn.fit(X_train, y_train)
        knn_models[k] = knn
    models = {
        "KNN (k=3)": knn_models[3],
        "KNN (k=7)": knn_models[7],
        "Neural Network": nn_model
    }
    comparison = {}
    for name, model in models.items():
        predictions = model.predict(X_test)
        comparison[name] = {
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
    plt.title("KNN vs Neural Network Performance")
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metrics")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()
    return comparison_df

# 6. Predict New Water Sample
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

# 7. Main Function
def main():
    print("================================")
    print(" WATER POTABILITY PREDICTION")
    print("   NEURAL NETWORK MODULE")
    print("================================")
    X, y = load_data()
    print("\nDataset loaded successfully.")
    print("Total samples:", len(X))
    print("Total features:", len(FEATURES))
    X_train, X_test, y_train, y_test = prepare_data(X, y)
    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))
    nn_model = train_neural_network(X_train, y_train)
    nn_metrics = evaluate_model(
        nn_model, X_test, y_test
    )
    while True:
        print("\n========== NEURAL NETWORK MENU ==========")
        print("1. View Neural Network Results")
        print("2. Compare KNN and Neural Network")
        print("3. Predict New Water Sample")
        print("4. Exit")
        choice = input("\nEnter your choice: ")
        if choice == "1":
            evaluate_model(
                nn_model, X_test, y_test
            )
        elif choice == "2":
            compare_models(
                nn_model,
                X_train, y_train,
                X_test, y_test
            )
        elif choice == "3":
            predict_water_sample(nn_model)
        elif choice == "4":
            print("\nExiting Neural Network Module.")
            break
        else:
            print("\nInvalid choice. Please try again.")
if __name__ == "__main__":
    main()
