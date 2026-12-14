"""
PMML export example: calibrated LogisticRegression with a tuned threshold.

Steps:
1. Check the PMML toolchain and which Java runtime will be used
2. Train a sigmoid-calibrated LogisticRegression with model_tuner
3. Export to PMML (patch, embedded threshold, parity check)
4. Score the PMML file on its own and compare to model_tuner

Requires: pip install "model_tuner[pmml]"
"""

if __name__ == "__main__":

    import os

    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.datasets import make_classification
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    import jpmml_evaluator
    import sklearn2pmml
    from jpmml_evaluator import make_evaluator

    from model_tuner import Model
    from model_tuner.pmml_export import _resolve_java_home, export_model_to_pmml

    # Always write to the repo root, regardless of where the script is run from
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PMML_PATH = os.path.join(SCRIPT_DIR, "..", "pmml_test_lr.pmml")

    ############################################################################
    ## Step 1: Check the environment
    ############################################################################

    # sklearn2pmml runs a Java converter and jpmml_evaluator scores the file
    # through JPype, so both need a Java runtime (system Java or jdk4py)
    print("-" * 80)
    print("Step 1: Environment")
    print("-" * 80)
    print("sklearn2pmml:", sklearn2pmml.__version__)
    print("jpmml_evaluator:", jpmml_evaluator.__version__)

    # None means system java on the PATH; a path means JAVA_HOME or jdk4py
    java_home = _resolve_java_home()
    print("Java source:", java_home or "system java on PATH")
    print("JAVA_HOME env:", os.environ.get("JAVA_HOME"))
    print()

    ############################################################################
    ## Step 2: Train a calibrated model
    ############################################################################

    # LogisticRegression + sigmoid calibration is the case sklearn2pmml gets
    # wrong on its own (calibrator fed the probability instead of the decision
    # score), so it is the best test of the patch in pmml_export.py
    print("-" * 80)
    print("Step 2: Train")
    print("-" * 80)

    # Synthetic data: 6 numeric features plus one categorical column
    X, y = make_classification(n_samples=1000, n_features=6, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    X["region"] = np.random.RandomState(0).choice(["north", "south", "west"], len(X))
    y = pd.Series(y, name="target")

    numeric_cols = [f"x{i}" for i in range(6)]

    # Impute + scale numerics, one-hot the categorical
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler())]),
                numeric_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"]),
        ]
    )

    model_lr = Model(
        name="pmml_test_lr",
        estimator_name="lr",
        estimator=LogisticRegression(max_iter=1000),
        model_type="classification",
        calibrate=True,
        calibration_method="sigmoid",
        pipeline_steps=[("ct", preprocessor)],
        grid={"lr__C": [0.1, 1.0]},
        stratify_y=True,
        scoring=["roc_auc"],
        random_state=222,
    )

    # Tune, fit on train, calibrate on validation (kfold=False, the exportable path)
    model_lr.grid_search_param_tuning(X, y, f1_beta_tune=True)
    X_train, y_train = model_lr.get_train_data(X, y)
    X_test, y_test = model_lr.get_test_data(X, y)

    model_lr.fit(X_train, y_train)
    model_lr.calibrateModel(X, y, f1_beta_tune=True)

    # The shape the exporter expects: CalibratedClassifierCV around a FrozenEstimator
    print(type(model_lr.estimator).__name__)
    print(type(model_lr.estimator.calibrated_classifiers_[0].estimator).__name__)
    print()

    ############################################################################
    ## Step 3: Export to PMML
    ############################################################################

    # Converts the model, patches the calibrator input, embeds the tuned
    # threshold and 100 verification rows, then scores the file with JPMML and
    # raises PMMLParityError if it disagrees with sklearn by more than 1e-5
    print("-" * 80)
    print("Step 3: Export")
    print("-" * 80)

    report = export_model_to_pmml(model_lr, PMML_PATH, X_test)
    for key, value in report.items():
        print(f"{key:>16}: {value}")
    print()

    ############################################################################
    ## Step 4: Score the PMML file on its own
    ############################################################################

    # Mimics a downstream consumer: only the .pmml file, no pickled sklearn
    # objects. verify() replays the verification rows embedded in the file.
    print("-" * 80)
    print("Step 4: Independent scoring")
    print("-" * 80)

    evaluator = make_evaluator(PMML_PATH, backend="jpype").verify()
    print("Embedded verification: passed")

    pmml_out = evaluator.evaluateAll(X_test)

    # Probabilities: PMML vs model_tuner's calibrated model
    pmml_proba = pmml_out["probability(1)"].to_numpy()
    mt_proba = model_lr.predict_proba(X_test)[:, 1]
    print("Max |PMML - model_tuner| probability:", np.abs(pmml_proba - mt_proba).max())

    # Labels: the PMML's thresholded field vs predict(optimal_threshold=True)
    pmml_labels = pmml_out["label_at_threshold"].astype(int).to_numpy()
    mt_labels = model_lr.predict(X_test, optimal_threshold=True)
    print(f"Tuned threshold: {model_lr.threshold[model_lr.scoring[0]]:.2f}")
    print("Labels identical:", np.array_equal(pmml_labels, mt_labels))
