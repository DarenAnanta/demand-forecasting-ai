import numpy as np

from src.features.build import build_prediction_set, build_training_set, feature_columns, origin_features, same_weekday_features


def test_origin_features_do_not_use_future(panel):
    o = 120
    Y2 = panel.Y.copy(); Y2[:, o + 1:] = 9999
    P2 = panel.P.copy(); P2[:, o + 1:] = 9999
    a, b = origin_features(panel.Y, panel.P, o), origin_features(Y2, P2, o)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], equal_nan=True, err_msg=k)


def test_same_weekday_points_to_past_days(panel):
    o = 120
    for h in (1, 6, 7, 8, 28):
        f = same_weekday_features(panel.Y, o, h)
        base = o + h - 7 * int(np.ceil(h / 7))
        assert base <= o and (o + h - base) % 7 == 0
        np.testing.assert_array_equal(f["sw_1"], panel.Y[:, base])


def test_lag_definition(panel):
    f = origin_features(panel.Y, panel.P, 50)
    np.testing.assert_array_equal(f["lag_1"], panel.Y[:, 50])
    np.testing.assert_array_equal(f["lag_7"], panel.Y[:, 44])
    np.testing.assert_allclose(f["mean_7"], panel.Y[:, 44:51].mean(1), rtol=1e-6)


def test_training_targets_inside_history(panel):
    hist = panel.truncate(150)
    tr = build_training_set(hist, horizon=28, step=7, min_history=56)
    assert (tr["origin"] + tr["h"] <= 150).all()
    i = tr.index[10]
    assert tr.loc[i, "target"] == hist.Y[tr.loc[i, "sku_idx"], tr.loc[i, "origin"] + tr.loc[i, "h"]]
    assert "target" not in feature_columns(tr) and "origin" not in feature_columns(tr)


def test_training_set_invariant_to_future_data(panel):
    hist = panel.truncate(150)
    tampered = panel.truncate(199); tampered.Y[:, 151:] = 1e6
    a = build_training_set(hist, 28, 7, 56)
    b = build_training_set(tampered.truncate(150), 28, 7, 56)
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def test_prediction_set_shape_and_calendar(panel):
    X = build_prediction_set(panel.truncate(120), 28)
    assert len(X) == 28 * panel.n_skus
    assert X["h"].min() == 1 and X["h"].max() == 28
    assert (X.loc[X.h == 1, "dow"] == panel.dates[121].dayofweek).all()
