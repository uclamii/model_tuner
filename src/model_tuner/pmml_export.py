"""
PMML export for fitted model_tuner models.

PMML (Predictive Model Markup Language) is an XML standard for trained models.
A PMML file can be scored without Python, e.g. from Java, Spark, or a REST
service, which is the main reason to export one.

The conversion itself is done by sklearn2pmml (JPMML-SkLearn under the hood).
This module adds three things on top of it:

1. It unwraps the shapes ``Model.estimator`` can take after fitting
   (plain Pipeline, imblearn Pipeline, or a prefit CalibratedClassifierCV).
2. It fixes a defect in how sklearn2pmml exports calibrated estimators that
   have a ``decision_function`` (e.g. LogisticRegression): the calibrator is
   wired to the base model's *probability*, while sklearn calibrates on the
   *decision score*. The file exports cleanly but gives wrong probabilities.
3. It always scores the written file with JPMML-Evaluator and compares the
   result to sklearn's own predictions, raising if they disagree. Silent
   mismatches are the main failure mode of PMML export, so this check is not
   optional.

Requirements: ``pip install "model_tuner[pmml]"``. That installs
``sklearn2pmml``, ``jpmml_evaluator``, ``JPype1`` and ``jdk4py`` (a Java
runtime packaged as a Python wheel). A system Java 11+ on the PATH is used if
present; otherwise the bundled jdk4py runtime is used.
"""

import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV

# Probabilities are clipped to [EPS, 1 - EPS] before taking logit(p), so a
# saturated base model gives a large finite score instead of +/- infinity.
EPS = 1e-15


class PMMLParityError(AssertionError):
    """Raised when the exported PMML does not reproduce sklearn's predictions."""


################################################################################
## Java discovery
################################################################################


def _resolve_java_home():
    """
    Find a Java runtime for sklearn2pmml (converter) and JPype (evaluator).

    Order of preference:
    1. JAVA_HOME already set by the user: respect it.
    2. A ``java`` executable on the PATH: let both tools find it themselves.
    3. The jdk4py wheel: point JAVA_HOME at its bundled runtime.

    Returns the java_home string to pass to sklearn2pmml, or None to let it
    use the PATH. Setting os.environ["JAVA_HOME"] matters for JPype, which
    reads it when it starts the JVM (once per Python process).
    """
    if os.environ.get("JAVA_HOME"):
        return os.environ["JAVA_HOME"]
    if shutil.which("java"):
        return None
    try:
        import jdk4py
    except ImportError:
        raise RuntimeError(
            "PMML export needs Java. Install it with "
            'pip install "model_tuner[pmml]" (bundles a Java runtime via '
            "jdk4py), or install Java 11+ system-wide."
        ) from None
    java_home = str(jdk4py.JAVA_HOME)
    os.environ["JAVA_HOME"] = java_home
    return java_home


################################################################################
## Unwrapping helpers
################################################################################


def _unwrap_frozen(estimator):
    """Return the estimator inside a FrozenEstimator, or the estimator itself."""
    if estimator.__class__.__name__ == "FrozenEstimator":
        return estimator.estimator
    return estimator


def _calibration_info(estimator):
    """
    Inspect a fitted estimator and describe its calibration.

    Returns a tuple ``(base_pipeline, method)`` where ``method`` is None for an
    uncalibrated model, else "sigmoid" or "isotonic".
    """
    if not isinstance(estimator, CalibratedClassifierCV):
        return estimator, None

    # model_tuner's kfold calibration (cv=n_splits) holds one calibrated copy
    # of the pipeline per fold and averages them. sklearn2pmml cannot export
    # that ensemble yet ("Field ... is already defined"), so refuse clearly.
    if len(estimator.calibrated_classifiers_) > 1:
        raise NotImplementedError(
            "PMML export does not support k-fold calibration "
            f"({len(estimator.calibrated_classifiers_)} calibrated folds). "
            "Calibrate with kfold=False to export this model."
        )

    # Prefit calibration: FrozenEstimator on sklearn >= 1.6, cv="prefit" before
    base = _unwrap_frozen(estimator.calibrated_classifiers_[0].estimator)

    # sklearn2pmml's GradientBoostingClassifier converter already emits a
    # field named decisionFunction(1), and the calibrator adds another with
    # the same name, so conversion fails inside Java. Refuse it here with a
    # clear message instead of a Java stack trace.
    final_step = base[-1] if hasattr(base, "steps") else base
    if type(final_step).__name__ == "GradientBoostingClassifier":
        raise NotImplementedError(
            "PMML export does not support calibrated GradientBoostingClassifier "
            "(sklearn2pmml field-name collision). Export it uncalibrated, or "
            "calibrate a different model (e.g. XGBoost, RandomForest)."
        )

    return base, estimator.method


def _needs_logit_patch(base, X_sample):
    """
    Decide whether the decisionFunction field must be patched.

    Only calibrated binary classifiers that expose ``decision_function`` are
    affected. The patch rebuilds the decision score as logit(probability),
    which is exact only when predict_proba == expit(decision_function).
    That holds for LogisticRegression, GradientBoosting and similar models,
    and we check it numerically rather than trusting a list of class names.
    """
    if not hasattr(base, "decision_function"):
        return False

    if len(base.classes_) != 2:
        raise NotImplementedError(
            "PMML export of calibrated multiclass models with a "
            "decision_function is not supported yet."
        )

    score = np.asarray(base.decision_function(X_sample), dtype=float)
    proba = base.predict_proba(X_sample)[:, 1]
    if not np.allclose(expit(score), proba, rtol=0, atol=1e-9):
        raise NotImplementedError(
            f"{type(base[-1]).__name__ if hasattr(base, 'steps') else type(base).__name__} "
            "has a decision_function that is not logit(predict_proba), so its "
            "calibrated PMML cannot be repaired. Export it uncalibrated, or "
            "calibrate a model without decision_function (e.g. tree ensembles)."
        )
    return True


################################################################################
## PMML patch: decisionFunction(1) := logit(probability(1))
################################################################################


def _patch_decision_function(path, positive_label):
    """
    Rewrite the calibrator's input field in place.

    sklearn2pmml emits:
        <OutputField name="decisionFunction(1)" feature="probability" value="1"/>
    i.e. a probability under a decision-score name. We rename that field to
    rawProbability(1) and redefine decisionFunction(1) as
        ln(p / (1 - p)),  p = clip(rawProbability(1), EPS, 1 - EPS)
    so every FieldRef to decisionFunction(1) (sigmoid or isotonic calibrator)
    now receives the true decision score.
    """
    # Re-register every namespace prefix from the original file. This matters
    # beyond tidiness: the embedded verification table refers to columns as
    # "data:x0" inside attribute values, so ElementTree's default renaming
    # (data -> ns1) would silently break those references.
    for _, (prefix, uri) in ET.iterparse(path, events=["start-ns"]):
        ET.register_namespace(prefix, uri)

    tree = ET.parse(path)
    root = tree.getroot()
    ns_uri = root.tag[1:].split("}")[0] if root.tag.startswith("{") else ""
    q = (lambda tag: f"{{{ns_uri}}}{tag}") if ns_uri else (lambda tag: tag)

    target_name = f"decisionFunction({positive_label})"
    raw_name = f"rawProbability({positive_label})"
    clip_name = f"clippedProbability({positive_label})"

    patched = 0
    for output in root.iter(q("Output")):
        fields = list(output)
        for idx, field in enumerate(fields):
            if (
                field.tag == q("OutputField")
                and field.get("name") == target_name
                and field.get("feature") == "probability"
            ):
                # 1. The original field keeps its meaning under an honest name
                field.set("name", raw_name)

                # 2. clippedProbability = max(min(raw, 1 - EPS), EPS)
                clip_field = ET.Element(
                    q("OutputField"),
                    name=clip_name,
                    optype="continuous",
                    dataType="double",
                    feature="transformedValue",
                    isFinalResult="false",
                )
                apply_max = ET.SubElement(clip_field, q("Apply"), function="max")
                apply_min = ET.SubElement(apply_max, q("Apply"), function="min")
                ET.SubElement(apply_min, q("FieldRef"), field=raw_name)
                ET.SubElement(apply_min, q("Constant"), dataType="double").text = repr(
                    1.0 - EPS
                )
                ET.SubElement(apply_max, q("Constant"), dataType="double").text = repr(
                    EPS
                )

                # 3. decisionFunction = ln(clipped / (1 - clipped))
                logit_field = ET.Element(
                    q("OutputField"),
                    name=target_name,
                    optype="continuous",
                    dataType="double",
                    feature="transformedValue",
                    isFinalResult="false",
                )
                apply_ln = ET.SubElement(logit_field, q("Apply"), function="ln")
                apply_div = ET.SubElement(apply_ln, q("Apply"), function="/")
                ET.SubElement(apply_div, q("FieldRef"), field=clip_name)
                apply_sub = ET.SubElement(apply_div, q("Apply"), function="-")
                ET.SubElement(apply_sub, q("Constant"), dataType="double").text = "1.0"
                ET.SubElement(apply_sub, q("FieldRef"), field=clip_name)

                # Output fields may reference earlier ones, so order matters
                output.insert(idx + 1, clip_field)
                output.insert(idx + 2, logit_field)
                patched += 1
                break

    if patched == 0:
        raise RuntimeError(
            f"Expected an OutputField named {target_name!r} to patch, found none. "
            "The sklearn2pmml output format may have changed."
        )

    tree.write(path, xml_declaration=True, encoding="UTF-8")


################################################################################
## Parity check
################################################################################


def _check_parity(path, estimator, X_sample, target_name, tol):
    """
    Score the PMML file with JPMML-Evaluator and compare to sklearn.

    Returns ``(max_diff, out)``: the maximum absolute difference and the
    evaluator's output frame. Raises PMMLParityError if the difference
    exceeds ``tol`` or if the evaluator reports row-level errors.
    """
    from jpmml_evaluator import make_evaluator

    evaluator = make_evaluator(path, backend="jpype").verify()
    out = evaluator.evaluateAll(X_sample)

    if "errors" in out.columns and out["errors"].notna().any():
        first = out["errors"].dropna().iloc[0]
        raise PMMLParityError(f"JPMML-Evaluator failed on some rows: {first}")

    if hasattr(estimator, "predict_proba"):
        expected = estimator.predict_proba(X_sample)
        columns = [f"probability({label})" for label in estimator.classes_]
        missing = [c for c in columns if c not in out.columns]
        if missing:
            raise PMMLParityError(
                f"PMML output is missing {missing}; got {list(out.columns)}"
            )
        actual = out[columns].to_numpy(dtype=float)
    else:
        expected = np.asarray(estimator.predict(X_sample), dtype=float)
        actual = out[target_name].to_numpy(dtype=float)

    max_diff = float(np.max(np.abs(actual - expected)))
    if not max_diff <= tol:  # also catches NaN
        raise PMMLParityError(
            f"PMML predictions differ from sklearn by up to {max_diff:.3e} "
            f"(tolerance {tol:.1e}). The exported file is not trustworthy."
        )
    return max_diff, out


def _check_threshold_labels(out, estimator, X_sample, threshold, field, tol):
    """
    Compare the PMML's thresholded labels to sklearn's.

    Rows whose probability lies within ``tol`` of the threshold are skipped:
    float32 scorers (XGBoost) can legitimately land on either side there.
    Returns the number of rows compared.
    """
    proba = estimator.predict_proba(X_sample)[:, 1]
    expected = np.where(proba > threshold, estimator.classes_[1], estimator.classes_[0])
    clear = np.abs(proba - threshold) > tol

    actual = out[field].to_numpy()
    mismatches = int(np.sum(actual[clear].astype(str) != expected[clear].astype(str)))
    if mismatches:
        raise PMMLParityError(
            f"{mismatches} rows get a different label from the PMML at "
            f"threshold {threshold}."
        )
    return int(clear.sum())


def _python_literal(value):
    """
    Render a scalar as a Python literal for ExpressionTransformer.

    NumPy 2 reprs scalars as 'np.int64(1)', which the expression parser
    cannot read, so convert NumPy scalars to built-in types first.
    """
    if isinstance(value, np.generic):
        value = value.item()
    return repr(value)


################################################################################
## Public API
################################################################################


def export_estimator_to_pmml(
    estimator,
    path,
    X_sample,
    target_name="y",
    tol=1e-5,
    n_verify=100,
    threshold=None,
    threshold_field="label_at_threshold",
):
    """
    Export a fitted sklearn/imblearn estimator to PMML and verify it.

    Parameters
    ----------
    estimator : fitted Pipeline or CalibratedClassifierCV
        Typically ``Model.estimator`` after fit or calibrateModel.
    path : str
        Output file path, e.g. "model.pmml".
    X_sample : pandas.DataFrame
        Raw input rows (same columns as training). Column names become the
        PMML input fields, and these rows drive the parity check.
    target_name : str, default "y"
        Name of the target field inside the PMML.
    tol : float, default 1e-5
        Maximum allowed absolute difference between PMML and sklearn outputs.
        XGBoost scores in float32, so differences around 1e-7 are normal.
    n_verify : int, default 100
        Rows embedded in the PMML as verification records, so any PMML
        consumer can self-check the file on load. Set 0 to skip.
    threshold : float or None, default None
        Binary classifiers only. Adds an output field that labels a row as
        the positive class when probability(positive) > threshold, matching
        model_tuner's predict(optimal_threshold=True). PMML's built-in
        predicted label always uses the most probable class (effectively
        0.5), so without this field consumers would get different labels
        from a tuned model.
    threshold_field : str, default "label_at_threshold"
        Name of that output field in the PMML.

    Returns
    -------
    dict with keys "path", "calibration", "patched", "max_abs_diff",
    "n_checked", "threshold", "n_labels_checked".
    """
    from sklearn2pmml import make_pmml_pipeline, sklearn2pmml
    from sklearn2pmml.decoration import Alias
    from sklearn2pmml.preprocessing import ExpressionTransformer

    if not isinstance(X_sample, pd.DataFrame):
        raise TypeError("X_sample must be a pandas DataFrame with named columns.")

    # Must run before the evaluator starts the JVM in _check_parity
    java_home = _resolve_java_home()

    base, method = _calibration_info(estimator)
    patch = method is not None and _needs_logit_patch(base, X_sample)

    pmml_pipeline = make_pmml_pipeline(
        estimator,
        active_fields=list(X_sample.columns),
        target_fields=[target_name],
    )

    if threshold is not None:
        classes = getattr(estimator, "classes_", None)
        if classes is None or len(classes) != 2:
            raise ValueError("threshold is only supported for binary classifiers.")
        # X[1] is the positive-class column of predict_proba inside the PMML
        expression = (
            f"{_python_literal(classes[1])} if X[1] > {_python_literal(float(threshold))} "
            f"else {_python_literal(classes[0])}"
        )
        pmml_pipeline.predict_proba_transformer = Alias(
            ExpressionTransformer(expression), threshold_field, prefit=True
        )

    if n_verify:
        # Verification records hold sklearn's own predictions, which are the
        # ground truth even for the cases we patch below. The default
        # precision (1e-13) is stricter than XGBoost's float32 math, so use
        # the same tolerance as our own parity check.
        pmml_pipeline.verify(X_sample.head(n_verify), precision=tol, zeroThreshold=tol)

    try:
        sklearn2pmml(pmml_pipeline, path, java_home=java_home)
    except RuntimeError as err:
        raise RuntimeError(
            "sklearn2pmml could not convert this estimator; see the Java "
            "output above for the cause."
        ) from err

    if patch:
        _patch_decision_function(path, positive_label=base.classes_[1])

    max_diff, out = _check_parity(path, estimator, X_sample, target_name, tol)

    n_labels_checked = None
    if threshold is not None:
        n_labels_checked = _check_threshold_labels(
            out, estimator, X_sample, threshold, threshold_field, tol
        )

    return {
        "path": path,
        "calibration": method,
        "patched": patch,
        "max_abs_diff": max_diff,
        "n_checked": len(X_sample),
        "threshold": threshold,
        "n_labels_checked": n_labels_checked,
    }


def export_model_to_pmml(
    model, path, X_sample, threshold="tuned", score=None, **kwargs
):
    """
    Export a fitted model_tuner ``Model`` to PMML and verify it.

    Thin wrapper around :func:`export_estimator_to_pmml` that pulls the fitted
    estimator off the Model. See that function for the other parameters.

    Parameters
    ----------
    threshold : "tuned", float, or None, default "tuned"
        "tuned" embeds the model's own threshold, ``model.threshold[score]``
        (0.5 unless F-beta tuning changed it), for binary classifiers and
        skips it otherwise. Pass a float to override, or None to omit.
    score : str, optional
        Which scoring metric's threshold to use; defaults to
        ``model.scoring[0]``, as in ``Model.predict(optimal_threshold=True)``.
    """
    if not hasattr(model, "estimator"):
        raise TypeError("Expected a fitted model_tuner Model.")

    if isinstance(threshold, str) and threshold == "tuned":
        classes = getattr(model.estimator, "classes_", None)
        is_binary = (
            model.model_type == "classification"
            and classes is not None
            and len(classes) == 2
        )
        score = score or model.scoring[0]
        threshold = float(model.threshold[score]) if is_binary else None

    return export_estimator_to_pmml(
        model.estimator, path, X_sample, threshold=threshold, **kwargs
    )


################################################################################
## Notebook-style export: base model in PMML, calibration applied in Python
################################################################################
#
#   * sigmoid : the Platt layer is embedded in the PMML via a StackingClassifier
#               whose meta LogisticRegression carries the fitted (A, B).
#   * isotonic: only the base pipeline goes into the PMML; the isotonic
#               thresholds are applied with np.interp at scoring time, exactly
#               as sklearn's IsotonicRegression.predict does. The thresholds
#               must be shipped with the PMML (see save_pmml_capsule).
#
# Supported: calibrated models whose final estimator has no decision_function
# (XGBoost, RandomForest, ...). For those, sklearn calibrates predict_proba,
# which is what the PMML outputs, so the Python-side calibration is exact.


def _check_notebook_supported(model):
    """Refuse the cases where the notebook method is wrong or cannot run."""
    estimator = model.estimator
    if not isinstance(estimator, CalibratedClassifierCV):
        raise TypeError(
            "export_calibrated_to_pmml expects a calibrated model "
            "(calibrate=True). Use export_model_to_pmml for uncalibrated models."
        )
    if len(estimator.calibrated_classifiers_) > 1:
        raise NotImplementedError(
            "k-fold calibration is not supported. Calibrate with kfold=False."
        )
    base = _unwrap_frozen(estimator.calibrated_classifiers_[0].estimator)
    if hasattr(base, "decision_function"):
        final_step = base[-1] if hasattr(base, "steps") else base
        raise NotImplementedError(
            f"{type(final_step).__name__} has a decision_function, so sklearn "
            "calibrates its decision score, while this method calibrates the "
            "PMML's probability; results would be wrong. Use "
            "export_model_to_pmml for this model."
        )


def export_calibrated_to_pmml(model_xgb, X_ref, y_ref, path="adult_income_xgb.pmml"):
    """
    Export model_xgb (a model_tuner Model wrapping CalibratedClassifierCV) to PMML.

    Returns a dict with:
      - 'method'      : 'sigmoid' or 'isotonic'
      - 'pmml_path'   : the written .pmml file
      - 'score'       : callable(X_df) -> calibrated P(class=1), matching
                        model_xgb.predict_proba(X)[:, 1]. For sigmoid the PMML
                        is self-contained; for isotonic it also applies the
                        stored thresholds.
      - 'calibration' : for isotonic, the (X_thresholds_, y_thresholds_) arrays
                        you must ship alongside the PMML.
    """
    from sklearn.calibration import _SigmoidCalibration
    from sklearn.ensemble import StackingClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn2pmml import sklearn2pmml
    from sklearn2pmml.pipeline import PMMLPipeline

    _check_notebook_supported(model_xgb)
    java_home = _resolve_java_home()

    cc = model_xgb.estimator.calibrated_classifiers_[0]
    base_pipeline = _unwrap_frozen(cc.estimator)
    calibrator = cc.calibrators[0]
    cols = np.array(list(X_ref.columns))

    # ---------------------------------------------------------------- SIGMOID
    if isinstance(calibrator, _SigmoidCalibration):
        A, B = calibrator.a_, calibrator.b_
        stack = StackingClassifier(
            estimators=[("base", base_pipeline)],
            final_estimator=LogisticRegression(),
            stack_method="predict_proba",
            cv="prefit",
            passthrough=False,
        )
        # only fits the meta-LR; overwritten with exact Platt params below
        stack.fit(X_ref.iloc[:200], y_ref.iloc[:200])
        stack.final_estimator_.coef_ = np.array([[-A]])
        stack.final_estimator_.intercept_ = np.array([-B])

        pp = PMMLPipeline([("classifier", stack)])
        pp.active_fields = cols
        sklearn2pmml(pp, path, with_repr=True, java_home=java_home)

        return {
            "method": "sigmoid",
            "pmml_path": path,
            "score": _make_scorer(path, None),
            "calibration": None,
        }

    # --------------------------------------------------------------- ISOTONIC
    elif isinstance(calibrator, IsotonicRegression):
        # Export ONLY the base pipeline; isotonic is applied at scoring time
        pp = PMMLPipeline([("classifier", base_pipeline)])
        pp.active_fields = cols
        sklearn2pmml(pp, path, with_repr=True, java_home=java_home)

        thresholds = (calibrator.X_thresholds_, calibrator.y_thresholds_)
        return {
            "method": "isotonic",
            "pmml_path": path,
            "score": _make_scorer(path, thresholds),
            "calibration": thresholds,
        }

    else:
        raise TypeError(
            f"Unsupported calibrator type: {type(calibrator).__name__}. "
            "Expected _SigmoidCalibration or IsotonicRegression."
        )


def _make_scorer(pmml_path, thresholds):
    """Build score(X) -> calibrated P(class=1) from a PMML file (+ thresholds)."""
    from jpmml_evaluator import make_evaluator

    _resolve_java_home()
    evaluator = make_evaluator(pmml_path, backend="jpype")

    if thresholds is None:

        def score(X):
            return evaluator.evaluateAll(X)["probability(1)"].values

    else:
        xt, yt = thresholds

        def score(X):
            raw = evaluator.evaluateAll(X)["probability(1)"].values
            return np.interp(raw, xt, yt)  # == IsotonicRegression.predict

    return score


def verify(model_xgb, result, X_sample):
    """Round-trip check: PMML-based score vs the real calibrated model."""
    pmml_p = result["score"](X_sample)
    real_p = model_xgb.predict_proba(X_sample)[:, 1]
    max_diff = float(np.max(np.abs(pmml_p - real_p)))
    match = np.all((pmml_p >= 0.5).astype(int) == (real_p >= 0.5).astype(int))
    print(f"Calibration method : {result['method']}")
    print(f"PMML file          : {result['pmml_path']}")
    print(f"Label match        : {match}")
    print(f"Max |proba diff|   : {max_diff:.3e}")
    print(real_p)
    print(pmml_p)
    return match, max_diff


def save_pmml_capsule(result, npz_path=None):
    """
    Save what a consumer needs besides the .pmml file.

    For isotonic, writes the thresholds to ``npz_path`` (default: the PMML
    path with .npz). For sigmoid the PMML is self-contained and nothing is
    written. Returns the .npz path, or None.
    """
    if result["method"] != "isotonic":
        return None
    npz_path = npz_path or os.path.splitext(result["pmml_path"])[0] + ".npz"
    x_thr, y_thr = result["calibration"]
    np.savez(npz_path, x=x_thr, y=y_thr)
    return npz_path


def load_pmml_capsule(pmml_path, npz_path=None):
    """
    Rebuild the score(X) function from saved files, without model_tuner objects.

    Pass ``npz_path`` for an isotonic export (thresholds applied after the
    PMML); omit it for a sigmoid export.
    """
    thresholds = None
    if npz_path is not None:
        saved = np.load(npz_path)
        thresholds = (saved["x"], saved["y"])
    return _make_scorer(pmml_path, thresholds)
