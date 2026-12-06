
import json
import time
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Define paths and configuration
# --------------------------------------------------

DATA_DIR = Path("Data/Raw")
MODEL_DIR = Path("Models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# MLflow experiment configuration
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Predictive Maintenance - Model Comparison")


# --------------------------------------------------
# 2. Load training and testing datasets
# --------------------------------------------------

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())


# --------------------------------------------------
# 3. Define cross-validation strategy
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

SCORING = "f1_macro"


# --------------------------------------------------
# 4. Define six classification algorithms
# --------------------------------------------------

models = {

    "Decision Tree": {
        "estimator": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "parameters": {
            "classifier__max_depth": [5, 10, None],
            "classifier__min_samples_split": [2, 10],
            "classifier__criterion": ["gini", "entropy"]
        }
    },

    "Bagging": {
        "estimator": BaggingClassifier(
            estimator=DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ),
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "parameters": {
            "classifier__n_estimators": [50, 100],
            "classifier__max_samples": [0.8, 1.0]
        }
    },

    "Random Forest": {
        "estimator": RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "parameters": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [10, None],
            "classifier__min_samples_split": [2, 10]
        }
    },

    "AdaBoost": {
    "estimator": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        random_state=RANDOM_STATE
    ),
    "parameters": {
        "classifier__n_estimators": [50, 100, 200],
        "classifier__learning_rate": [0.05, 0.1, 0.5],
        "classifier__estimator__max_depth": [1, 2, 3]
    }
},

    "XGBoost": {
        "estimator": XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=1
        ),
        "parameters": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1]
        }
    }
}


# --------------------------------------------------
# 5. Train and tune all six models
# --------------------------------------------------

results = []
best_model = None
best_model_name = None
best_cv_score = -1
best_parameters = None

for model_name, config in models.items():

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", config["estimator"])
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=config["parameters"],
        scoring=SCORING,
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=1
    )

    start_time = time.time()

    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time

    # Best fitted pipeline for this algorithm
    tuned_model = grid_search.best_estimator_

    # Test-set predictions
    y_pred = tuned_model.predict(X_test)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    print("\nBest parameters:", grid_search.best_params_)
    print("Best CV F1-score:", grid_search.best_score_)

    print("\nTest-set performance:")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Log experiment to MLflow
    with mlflow.start_run(run_name=model_name):

        mlflow.log_param("algorithm", model_name)
        mlflow.log_param("scoring_metric", SCORING)
        mlflow.log_param("cross_validation_folds", 5)

        mlflow.log_params({
            key: str(value)
            for key, value in grid_search.best_params_.items()
        })

        mlflow.log_metric(
            "best_cv_f1_score", grid_search.best_score_
        )

        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_precision_class_1", precision)
        mlflow.log_metric("test_recall_class_1", recall)
        mlflow.log_metric("test_f1_class_1", f1)
        mlflow.log_metric("training_time_seconds", training_time)

        mlflow.sklearn.log_model(
            tuned_model,
            artifact_path="model"
        )

    # Store results
    results.append({
        "Algorithm": model_name,
        "Best_CV_F1": grid_search.best_score_,
        "Test_Accuracy": accuracy,
        "Test_Precision": precision,
        "Test_Recall": recall,
        "Test_F1": f1,
        "Training_Time_Seconds": training_time,
        "Best_Parameters": str(grid_search.best_params_)
    })

    # Select best model using CV F1-score
    if grid_search.best_score_ > best_cv_score:

        best_cv_score = grid_search.best_score_
        best_model = tuned_model
        best_model_name = model_name
        best_parameters = grid_search.best_params_


# --------------------------------------------------
# 6. Save model comparison results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Best_CV_F1",
    ascending=False
)

results_df.to_csv(
    MODEL_DIR / "model_results.csv",
    index=False
)


# --------------------------------------------------
# 7. Save the best fitted pipeline
# --------------------------------------------------

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

with open(
    MODEL_DIR / "best_model_parameters.json",
    "w"
) as file:

    json.dump(
        {
            "best_algorithm": best_model_name,
            "best_cv_f1_score": float(best_cv_score),
            "best_parameters": best_parameters
        },
        file,
        indent=4,
        default=str
    )


# --------------------------------------------------
# 8. Display final comparison
# --------------------------------------------------

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df[
        [
            "Algorithm",
            "Best_CV_F1",
            "Test_Accuracy",
            "Test_Precision",
            "Test_Recall",
            "Test_F1"
        ]
    ].to_string(index=False)
)

print("\nBest algorithm:", best_model_name)
print("Best CV F1-score:", best_cv_score)
print("Best parameters:", best_parameters)

print("\nSaved model files:")

for file in sorted(MODEL_DIR.iterdir()):
    print(file)

print("\nModel building and experiment tracking completed!")
