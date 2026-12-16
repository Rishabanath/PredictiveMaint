

import time
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.tree import DecisionTreeClassifier
import json
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Paths and configuration
# -------------------------------------------------
-

DATA_DIR = Path("Data/Processed")
MODEL_DIR = Path("Models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SCORING = "f1_macro"

# MLflow configuration
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment(
    "Predictive Maintenance - Model Comparison"
)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
X_test = pd.read_csv(DATA_DIR / "X_test_scaled.csv")

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
).squeeze("columns")

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
).squeeze("columns")

print("Training features:", X_train_scaled.shape)
print("Testing features:", X_test_scaled.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

# --------------------------------------------------
# 3. Cross-validation configuration
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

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

    "Gradient Boosting": {
        "estimator": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "parameters": {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [2, 3]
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
        
        ("classifier", config["estimator"])
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=config["parameters"],
        scoring=SCORING,
        cv=cv,
        refit=True,
        n_jobs=-1,
        verbose=1
    )

    start_time = time.time()

    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time

    tuned_model = grid_search.best_estimator_

    print("\nBest parameters:", grid_search.best_params_)
    print("Best CV macro F1:", grid_search.best_score_)


    # Record parent and candidate child runs in MLflow
    with mlflow.start_run(run_name=model_name) as parent_run:

        mlflow.log_param("algorithm", model_name)
        mlflow.log_param("scoring_metric", SCORING)
        mlflow.log_param("cross_validation_folds", 5)

        cv_results = grid_search.cv_results_

        # Log every hyperparameter combination as a nested run
        for candidate_index, params in enumerate(
            cv_results["params"]
        ):

            with mlflow.start_run(
                run_name=f"Candidate_{candidate_index + 1:03d}",
                nested=True
            ):

                mlflow.log_param("algorithm", model_name)

                mlflow.log_params({
                    key: str(value)
                    for key, value in params.items()
                })

                mlflow.log_metric(
                    "mean_cv_f1_macro",
                    float(cv_results["mean_test_score"][candidate_index])
                )

                mlflow.log_metric(
                    "parameter_rank",
                    int(cv_results["rank_test_score"][candidate_index])
                )

        # Log best model information in parent run
        mlflow.log_params({
            key: str(value)
            for key, value in grid_search.best_params_.items()
        })

        mlflow.log_metric(
            "best_cv_macro_f1",
            float(grid_search.best_score_)
        )

        mlflow.log_metric(
            "training_time_seconds",
            training_time
        )




    results.append({
        "Algorithm": model_name,
        "Best_CV_Macro_F1": grid_search.best_score_,
        "Training_Time_Seconds": training_time,
        "Best_Parameters": str(grid_search.best_params_)
    })

    # Select best model using CV score only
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
    by="Best_CV_Macro_F1",
    ascending=False
)

results_df.to_csv(
    MODEL_DIR / "model_results.csv",
    index=False
)

# --------------------------------------------------
# 7. Select classification threshold using
#    training-set out-of-fold probabilities
# --------------------------------------------------

print("\nGenerating training OOF probabilities...")

oof_probabilities = cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

threshold_results = []

thresholds = [
    round(x, 2)
    for x in [
        0.30, 0.35, 0.40, 0.45, 0.50,
        0.55, 0.60, 0.65, 0.70
    ]
]

for threshold in thresholds:

    oof_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    macro_f1 = f1_score(
        y_train,
        oof_predictions,
        average="macro"
    )

    threshold_results.append({
        "Threshold": threshold,
        "Training_OOF_Macro_F1": macro_f1
    })

threshold_df = pd.DataFrame(threshold_results)

threshold_df.to_csv(
    MODEL_DIR / "threshold_results.csv",
    index=False
)

best_threshold_row = threshold_df.loc[
    threshold_df["Training_OOF_Macro_F1"].idxmax()
]

best_threshold = float(
    best_threshold_row["Threshold"]
)

best_threshold_score = float(
    best_threshold_row["Training_OOF_Macro_F1"]
)

print("\nThreshold comparison:")
print(threshold_df.to_string(index=False))

print("\nSelected threshold:", best_threshold)
print("Training OOF macro F1:", best_threshold_score)

# --------------------------------------------------
# 8. Final evaluation on untouched test data
# --------------------------------------------------

test_probabilities = best_model.predict_proba(
    X_test
)[:, 1]

y_pred = (
    test_probabilities >= best_threshold
).astype(int)

test_accuracy = accuracy_score(y_test, y_pred)

test_macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=[0, 1],
        zero_division=0
    )
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print("\n" + "=" * 60)
print("FINAL TEST SET EVALUATION")
print("=" * 60)

print("Selected algorithm:", best_model_name)
print("Selected threshold:", best_threshold)
print("Test accuracy:", test_accuracy)
print("Test macro F1:", test_macro_f1)

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )
    with open(
    MODEL_DIR / "classification_report.txt",
    "w"
) as file:
    file.write(report_text)
)

# --------------------------------------------------
# 9. Save final model and evaluation results
# --------------------------------------------------

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

final_parameters = {
    "best_algorithm": best_model_name,
    "best_cv_macro_f1": float(best_cv_score),
    "best_parameters": best_parameters,
    "classification_threshold": best_threshold,
    "threshold_selection_method": (
        "Training set 5-fold out-of-fold predictions; "
        "highest macro F1"
    ),
    "training_oof_macro_f1": best_threshold_score,
    "test_accuracy": float(test_accuracy),
    "test_macro_f1": float(test_macro_f1)
}

with open(
    MODEL_DIR / "best_model_parameters.json",
    "w"
) as file:

    json.dump(
        final_parameters,
        file,
        indent=4,
        default=str
    )

final_metrics = {
    "accuracy": float(test_accuracy),
    "macro_f1": float(test_macro_f1),
    "class_0": {
        "precision": float(precision[0]),
        "recall": float(recall[0]),
        "f1_score": float(f1[0]),
        "support": int(support[0])
    },
    "class_1": {
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1_score": float(f1[1]),
        "support": int(support[1])
    },
    "confusion_matrix": cm.tolist(),
    "classification_report": report
}

with open(
    MODEL_DIR / "final_test_metrics.json",
    "w"
) as file:

    json.dump(
        final_metrics,
        file,
        indent=4
    )

# --------------------------------------------------
# 10. Log final selected model in MLflow
# --------------------------------------------------

with mlflow.start_run(
    run_name="Final Selected Model"
):

    mlflow.log_param("best_algorithm", best_model_name)
    mlflow.log_param("classification_threshold", best_threshold)
    mlflow.log_param("threshold_selection_method", "Training OOF macro F1")
    mlflow.log_param("scoring_metric", SCORING)

    mlflow.log_metric("best_cv_macro_f1", best_cv_score)
    mlflow.log_metric("training_oof_macro_f1", best_threshold_score)

    mlflow.log_metric("test_accuracy", test_accuracy)
    mlflow.log_metric("test_macro_f1", test_macro_f1)

    for class_index in [0, 1]:

        mlflow.log_metric(
            f"test_precision_class_{class_index}",
            precision[class_index]
        )

        mlflow.log_metric(
            f"test_recall_class_{class_index}",
            recall[class_index]
        )

        mlflow.log_metric(
            f"test_f1_class_{class_index}",
            f1[class_index]
        )

    input_example = X_train.head(5).astype("float64")

    mlflow.sklearn.log_model(
        sk_model=best_model,
        name="model",
        input_example=input_example,
        skops_trusted_types=[
          "xgboost.core.Booster",
          "xgboost.sklearn.XGBClassifier"
        ]
    )

    mlflow.log_dict(
        final_metrics,
        "final_test_metrics.json"
    )

   
# --------------------------------------------------
# 11. Display final results
# --------------------------------------------------

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nBest algorithm:", best_model_name)
print("Best CV macro F1:", best_cv_score)
print("Selected threshold:", best_threshold)
print("Final test macro F1:", test_macro_f1)

print("\nSaved model files:")

for file in sorted(MODEL_DIR.iterdir()):
    print(file)

print("\nModel building and MLflow tracking completed!")

