"""
Tests for model_tuner.pmml_export.

Every test exports a fitted estimator to PMML, scores the file with
JPMML-Evaluator and relies on the module's own parity check. The whole
module is skipped when the PMML extra (pip install "model_tuner[pmml]")
or a Java runtime is unavailable.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn2pmml")
pytest.importorskip("jpmml_evaluator")
pytest.importorskip("jpype")

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from model_tuner import Model
from model_tuner import pmml_export
from model_tuner.pmml_export import (
    PMMLParityError,
    export_estimator_to_pmml,
    export_model_to_pmml,
)

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # sklearn < 1.6
    FrozenEstimator = None

try:
    pmml_export._resolve_java_home()
except RuntimeError:
    pytest.skip("No Java runtime available for PMML export", allow_module_level=True)


################################################################################
## Fixtures and helpers
################################################################################

NUMERIC = [f"x{i}" for i in range(6)]


@pytest.fixture(scope="module")
def data():
    """Binary data with numeric features and one categorical column."""
    X, y = make_classification(n_samples=400, n_features=6, random_state=0)
    X = pd.DataFrame(X, columns=NUMERIC)
    X["region"] = np.random.RandomState(0).choice(["north", "south", "west"], len(X))
    return X, pd.Series(y, name="target")


def make_preprocessor():
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]),
                NUMERIC,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"]),
        ]
    )


def make_estimator(name):
    return {
        "lr": LogisticRegression(max_iter=1000),
        "rf": RandomForestClassifier(n_estimators=30, random_state=0),
        "xgb": XGBClassifier(n_estimators=30, random_state=0),
    }[name]


def fit_pipeline(X, y, name):
    return Pipeline([("pre", make_preprocessor()), ("clf", make_estimator(name))]).fit(
        X, y
    )


def calibrate_prefit(base, X, y, method):
    """Mirror model_tuner's kfold=False calibration on either sklearn API."""
    if FrozenEstimator is not None:
        return CalibratedClassifierCV(FrozenEstimator(base), method=method).fit(X, y)
    return CalibratedClassifierCV(base, cv="prefit", method=method).fit(X, y)


################################################################################
## Supported estimators x calibration methods
################################################################################


@pytest.mark.parametrize("name", ["lr", "rf", "xgb"])
@pytest.mark.parametrize("method", [None, "sigmoid", "isotonic"])
def test_export_matches_sklearn(data, tmp_path, name, method):
    X, y = data
    estimator = fit_pipeline(X, y, name)
    if method is not None:
        estimator = calibrate_prefit(estimator, X, y, method)

    report = export_estimator_to_pmml(
        estimator, str(tmp_path / "model.pmml"), X, threshold=0.3
    )

    assert report["max_abs_diff"] <= 1e-5
    assert report["calibration"] == method
    # Only calibrated models with a decision_function need the logit patch
    assert report["patched"] == (method is not None and name == "lr")
    assert report["n_labels_checked"] > 0


def test_imblearn_pipeline_with_smote(data, tmp_path):
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    X, y = data
    base = ImbPipeline(
        [
            ("pre", make_preprocessor()),
            ("resampler", SMOTE(random_state=0)),
            ("clf", make_estimator("lr")),
        ]
    ).fit(X, y)
    calibrated = calibrate_prefit(base, X, y, "sigmoid")

    report = export_estimator_to_pmml(calibrated, str(tmp_path / "smote.pmml"), X)
    assert report["patched"]
    assert report["max_abs_diff"] <= 1e-5


def test_string_class_labels(data, tmp_path):
    X, y = data
    y_str = y.map({0: "no", 1: "yes"})
    calibrated = calibrate_prefit(fit_pipeline(X, y_str, "lr"), X, y_str, "isotonic")

    report = export_estimator_to_pmml(
        calibrated, str(tmp_path / "labels.pmml"), X, threshold=0.3
    )
    assert report["max_abs_diff"] <= 1e-5
    assert report["n_labels_checked"] > 0


################################################################################
## model_tuner Model wrapper
################################################################################


@pytest.fixture(scope="module")
def tuned_model(data):
    """A calibrated model_tuner Model with an F-beta tuned threshold."""
    X, y = data
    model = Model(
        name="pmml_test",
        estimator_name="lr",
        estimator=LogisticRegression(max_iter=1000),
        model_type="classification",
        calibrate=True,
        calibration_method="sigmoid",
        pipeline_steps=[("ct", make_preprocessor())],
        grid={"lr__C": [0.1, 1.0]},
        stratify_y=True,
        scoring=["roc_auc"],
        random_state=222,
        display=False,
    )
    model.grid_search_param_tuning(X, y, f1_beta_tune=True)
    X_train, y_train = model.get_train_data(X, y)
    model.fit(X_train, y_train)
    model.calibrateModel(X, y, f1_beta_tune=True)
    return model


def test_model_wrapper_embeds_tuned_threshold(data, tuned_model, tmp_path):
    from jpmml_evaluator import make_evaluator

    X, y = data
    X_test, _ = tuned_model.get_test_data(X, y)
    path = str(tmp_path / "tuned.pmml")

    report = export_model_to_pmml(tuned_model, path, X_test)
    assert report["threshold"] == pytest.approx(tuned_model.threshold["roc_auc"])

    # A consumer reading label_at_threshold gets model_tuner's labels
    out = make_evaluator(path, backend="jpype").evaluateAll(X_test)
    pmml_labels = out["label_at_threshold"].astype(int).to_numpy()
    expected = tuned_model.predict(X_test, optimal_threshold=True)
    np.testing.assert_array_equal(pmml_labels, expected)


def test_model_wrapper_threshold_none(data, tuned_model, tmp_path):
    from jpmml_evaluator import make_evaluator

    X, y = data
    X_test, _ = tuned_model.get_test_data(X, y)
    path = str(tmp_path / "plain.pmml")

    report = export_model_to_pmml(tuned_model, path, X_test, threshold=None)
    assert report["threshold"] is None

    out = make_evaluator(path, backend="jpype").evaluateAll(X_test)
    assert "label_at_threshold" not in out.columns


################################################################################
## Clear errors for unsupported cases
################################################################################


def test_kfold_calibration_not_supported(data, tmp_path):
    X, y = data
    pipe = Pipeline([("pre", make_preprocessor()), ("clf", make_estimator("rf"))])
    kfold_calibrated = CalibratedClassifierCV(pipe, cv=3).fit(X, y)

    with pytest.raises(NotImplementedError, match="k-fold calibration"):
        export_estimator_to_pmml(kfold_calibrated, str(tmp_path / "kf.pmml"), X)


def test_decision_function_not_logit_is_refused(data, tmp_path):
    """SVC's predict_proba is not expit(decision_function), so no safe patch."""
    X, y = data
    base = Pipeline(
        [("pre", make_preprocessor()), ("clf", SVC(probability=True, random_state=0))]
    ).fit(X, y)
    calibrated = calibrate_prefit(base, X, y, "sigmoid")

    with pytest.raises(NotImplementedError, match="not logit"):
        export_estimator_to_pmml(calibrated, str(tmp_path / "svc.pmml"), X)


def test_calibrated_gradient_boosting_not_supported(data, tmp_path):
    """sklearn2pmml cannot convert this combination; we refuse it clearly."""
    X, y = data
    base = Pipeline(
        [
            ("pre", make_preprocessor()),
            ("clf", GradientBoostingClassifier(n_estimators=20, random_state=0)),
        ]
    ).fit(X, y)
    calibrated = calibrate_prefit(base, X, y, "sigmoid")

    with pytest.raises(NotImplementedError, match="GradientBoostingClassifier"):
        export_estimator_to_pmml(calibrated, str(tmp_path / "gbc.pmml"), X)


def test_uncalibrated_gradient_boosting(data, tmp_path):
    """Without calibration, GradientBoosting exports fine."""
    X, y = data
    base = Pipeline(
        [
            ("pre", make_preprocessor()),
            ("clf", GradientBoostingClassifier(n_estimators=20, random_state=0)),
        ]
    ).fit(X, y)

    report = export_estimator_to_pmml(
        base, str(tmp_path / "gbc.pmml"), X, threshold=0.3
    )
    assert report["max_abs_diff"] <= 1e-5


def test_threshold_rejected_for_multiclass(tmp_path):
    X, y = make_classification(
        n_samples=300, n_features=6, n_informative=4, n_classes=3, random_state=0
    )
    X = pd.DataFrame(X, columns=NUMERIC)
    estimator = Pipeline(
        [("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
    ).fit(X, y)

    with pytest.raises(ValueError, match="binary"):
        export_estimator_to_pmml(estimator, str(tmp_path / "mc.pmml"), X, threshold=0.3)


def test_x_sample_must_be_dataframe(data, tmp_path):
    X, y = data
    estimator = fit_pipeline(X, y, "rf")

    with pytest.raises(TypeError, match="DataFrame"):
        export_estimator_to_pmml(estimator, str(tmp_path / "np.pmml"), X.to_numpy())


################################################################################
## The parity check itself
################################################################################


def test_parity_check_catches_unpatched_calibration(data, tmp_path, monkeypatch):
    """
    Disable the logit patch and confirm the export fails loudly instead of
    writing a file with wrong probabilities. This guards the core promise of
    the module: no silent mismatches.
    """
    X, y = data
    calibrated = calibrate_prefit(fit_pipeline(X, y, "lr"), X, y, "sigmoid")
    monkeypatch.setattr(pmml_export, "_needs_logit_patch", lambda base, X_sample: False)

    # Either the embedded verification records or our own comparison fires
    with pytest.raises(Exception) as excinfo:
        export_estimator_to_pmml(calibrated, str(tmp_path / "bad.pmml"), X)
    assert isinstance(excinfo.value, PMMLParityError) or "do not match" in str(
        excinfo.value
    )


def test_own_parity_check_without_embedded_verification(data, tmp_path, monkeypatch):
    """With n_verify=0 only our comparison stands between a bad file and the user."""
    X, y = data
    calibrated = calibrate_prefit(fit_pipeline(X, y, "lr"), X, y, "sigmoid")
    monkeypatch.setattr(pmml_export, "_needs_logit_patch", lambda base, X_sample: False)

    with pytest.raises(PMMLParityError, match="differ from sklearn"):
        export_estimator_to_pmml(calibrated, str(tmp_path / "bad.pmml"), X, n_verify=0)


################################################################################
## Regression
################################################################################


@pytest.mark.parametrize("name", ["linear", "rf"])
def test_regression_export(tmp_path, name):
    from sklearn.datasets import make_regression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    X, y = make_regression(n_samples=300, n_features=5, noise=5.0, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    regressor = {
        "linear": LinearRegression(),
        "rf": RandomForestRegressor(n_estimators=20, random_state=0),
    }[name]
    estimator = Pipeline([("sc", StandardScaler()), ("reg", regressor)]).fit(X, y)

    # Regression outputs are on the target's scale, so use a relative tolerance
    report = export_estimator_to_pmml(
        estimator, str(tmp_path / "reg.pmml"), X, tol=1e-6 * np.abs(y).max()
    )
    assert report["calibration"] is None
    assert report["threshold"] is None
    assert report["max_abs_diff"] <= 1e-6 * np.abs(y).max()


################################################################################
## Java discovery (no JVM needed: lookups are monkeypatched)
################################################################################


def test_java_home_env_is_respected(monkeypatch):
    monkeypatch.setenv("JAVA_HOME", "/opt/custom-java")
    assert pmml_export._resolve_java_home() == "/opt/custom-java"


def test_system_java_on_path_is_used(monkeypatch):
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setattr(pmml_export.shutil, "which", lambda cmd: "/usr/bin/java")
    assert pmml_export._resolve_java_home() is None


def test_bundled_jdk4py_fallback(monkeypatch):
    import sys
    import types

    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setattr(pmml_export.shutil, "which", lambda cmd: None)
    fake = types.SimpleNamespace(JAVA_HOME="/fake/jdk4py/java-runtime")
    monkeypatch.setitem(sys.modules, "jdk4py", fake)

    assert pmml_export._resolve_java_home() == "/fake/jdk4py/java-runtime"
    # JPype reads JAVA_HOME when it starts the JVM, so it must be set too
    assert pmml_export.os.environ["JAVA_HOME"] == "/fake/jdk4py/java-runtime"


def test_no_java_anywhere_gives_install_hint(monkeypatch):
    import sys

    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setattr(pmml_export.shutil, "which", lambda cmd: None)
    monkeypatch.setitem(sys.modules, "jdk4py", None)  # makes the import fail

    with pytest.raises(RuntimeError, match=r"model_tuner\[pmml\]"):
        pmml_export._resolve_java_home()


################################################################################
## Notebook-style export (export_calibrated_to_pmml)
################################################################################


def _calibrated_model(data, name, method):
    """A model-like object holding a prefit CalibratedClassifierCV."""
    from types import SimpleNamespace

    X, y = data
    calibrated = calibrate_prefit(fit_pipeline(X, y, name), X, y, method)
    return SimpleNamespace(estimator=calibrated, predict_proba=calibrated.predict_proba)


@pytest.fixture
def numpy_file_header(monkeypatch):
    """
    Restore NumPy's .npy/.npz file header for this test.

    model_tuner.pickleObjects sets np.lib.format.MAGIC_PREFIX to a tuple, and
    that change persists for the whole pytest session, so np.savez/np.load
    fail in any test that runs after test_pickleObjects.py.
    """
    monkeypatch.setattr(np.lib.format, "MAGIC_PREFIX", b"\x93NUMPY")


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_notebook_export_matches_and_reloads(data, tmp_path, method, numpy_file_header):
    from model_tuner.pmml_export import (
        export_calibrated_to_pmml,
        load_pmml_capsule,
        save_pmml_capsule,
        verify,
    )

    X, y = data
    model = _calibrated_model(data, "xgb", method)
    result = export_calibrated_to_pmml(model, X, y, str(tmp_path / f"{method}.pmml"))
    assert result["method"] == method

    match, max_diff = verify(model, result, X)
    assert match
    assert max_diff <= 1e-6  # XGBoost float32 math

    # Saved files rebuild the same scorer
    npz_path = save_pmml_capsule(result)
    assert (npz_path is None) == (method == "sigmoid")
    reloaded = load_pmml_capsule(result["pmml_path"], npz_path)
    np.testing.assert_array_equal(reloaded(X), result["score"](X))


def test_notebook_export_refuses_decision_function_models(data, tmp_path):
    from model_tuner.pmml_export import export_calibrated_to_pmml

    X, y = data
    model = _calibrated_model(data, "lr", "isotonic")
    with pytest.raises(NotImplementedError, match="decision_function"):
        export_calibrated_to_pmml(model, X, y, str(tmp_path / "lr.pmml"))
