import numpy as np
import pytest

from src.api import predict_payload
from src.preprocessing import TARGET, clean_data
from src.synthetic import FEATURES, make_synthetic
from src.train import make_pipeline, scores


def test_synthetic_schema_and_labelled_rate():
    df = make_synthetic(2000, seed=1)
    assert list(df.columns) == FEATURES + [TARGET]
    assert 0.02 < df[TARGET].mean() < 0.20
    assert df["MonthlyIncome"].isna().any()  # missingness exercised


def test_synthetic_is_deterministic():
    a, b = make_synthetic(100, seed=7), make_synthetic(100, seed=7)
    assert a.equals(b)


def test_pipeline_trains_and_scores_sane():
    df = clean_data(make_synthetic(3000, seed=3))
    model = make_pipeline(None, {"max_iter": 50, "learning_rate": 0.08,
                                 "max_leaf_nodes": 15})
    model.fit(df[FEATURES], df[TARGET])
    p = model.predict_proba(df[FEATURES])[:, 1]
    s = scores(df[TARGET].to_numpy(), p)
    assert s["roc_auc"] > 0.6 and 0 <= s["brier"] <= 0.25


def test_api_payload_validation_and_band():
    df = clean_data(make_synthetic(2000, seed=5))
    model = make_pipeline(None, {"max_iter": 50, "learning_rate": 0.08,
                                 "max_leaf_nodes": 15}).fit(df[FEATURES], df[TARGET])
    payload = {f: 0.0 for f in FEATURES}
    payload.update(age=45, MonthlyIncome=5000, DebtRatio=0.3,
                   RevolvingUtilizationOfUnsecuredLines=0.2)
    out = predict_payload(payload, model=model)
    assert 0 <= out["default_probability"] <= 1
    assert out["risk_band"] in {"Low", "Medium", "High"}
    with pytest.raises(ValueError):
        predict_payload({"age": 45}, model=model)
