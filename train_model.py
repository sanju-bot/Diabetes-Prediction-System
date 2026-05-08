import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder
)

from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    "Datasets/diabetes_prediction_dataset.csv"
)

print("Dataset Loaded Successfully")

print(df.head())

# =========================
# HANDLE MISSING VALUES
# =========================

df = df.dropna()

# =========================
# ENCODE CATEGORICAL DATA
# =========================

label_encoder_gender = LabelEncoder()

label_encoder_smoking = LabelEncoder()

df["gender"] = label_encoder_gender.fit_transform(
    df["gender"]
)

df["smoking_history"] = label_encoder_smoking.fit_transform(
    df["smoking_history"]
)

# =========================
# FEATURES AND TARGET
# =========================

X = df.drop("diabetes", axis=1)

y = df["diabetes"]

# Save feature names
feature_names = X.columns.tolist()

# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# MACHINE LEARNING MODELS
# =========================

models = {

    "Logistic Regression":

        LogisticRegression(
            max_iter=5000
        ),

    "Decision Tree":

        DecisionTreeClassifier(
            criterion='gini',
            max_depth=6,
            random_state=42
        ),

    "Random Forest":

        RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42
        )
}

# =========================
# TRAINING AND EVALUATION
# =========================

model_names = []

accuracies = []

best_model = None

best_accuracy = 0

print("\n===== MODEL ACCURACIES =====\n")

for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Test Accuracy
    test_accuracy = accuracy_score(
        y_test,
        predictions
    )

    # Cross Validation
    cv_scores = cross_val_score(
        model,
        X,
        y,
        cv=5
    )

    cv_accuracy = cv_scores.mean()

    # Final Accuracy
    final_accuracy = (
        test_accuracy + cv_accuracy
    ) / 2

    print(f"{name} Accuracy: {final_accuracy:.4f}")

    model_names.append(name)

    accuracies.append(final_accuracy)

    # Best model selection
    if final_accuracy > best_accuracy:

        best_accuracy = final_accuracy

        best_model = model

# =========================
# BEST MODEL
# =========================

print("\n===== BEST MODEL SELECTED =====")

print(
    "Best Accuracy:",
    round(best_accuracy, 4)
)

# =========================
# SAVE MODEL FILES
# =========================

pickle.dump(
    best_model,
    open("models/best_model.pkl", "wb")
)

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

pickle.dump(
    feature_names,
    open("models/feature_names.pkl", "wb")
)

pickle.dump(
    label_encoder_gender,
    open("models/gender_encoder.pkl", "wb")
)

pickle.dump(
    label_encoder_smoking,
    open("models/smoking_encoder.pkl", "wb")
)

print("\nModel Files Saved Successfully")

# =========================
# VISUALIZATION
# =========================

plt.figure(figsize=(8, 5))

plt.bar(model_names, accuracies)

plt.xlabel("Algorithms")

plt.ylabel("Accuracy")

plt.title(
    "Diabetes Prediction Model Comparison"
)

plt.show()