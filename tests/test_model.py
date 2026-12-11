from radar.evaluation import detector_report
from radar.model import PriceModel, score


def test_model_beats_baseline_and_detects_planted(synthetic_small, tmp_path):
    scored, model, metrics = score(synthetic_small, folds=3)
    # Synthetic noise is calibrated so the model error is close to the one on real listings (~12%).
    assert 0.07 < metrics["gbm"]["median_ape"] < 0.17
    assert metrics["gbm"]["median_ape"] < metrics["baseline_ridge"]["median_ape"]

    report = detector_report(scored)
    base_rate = report["planted"]["underpriced"] / len(scored)
    assert report["strong"]["precision"] > 5 * base_rate  # at least 5x better than picking at random
    assert report["strong_or_possible"]["recall"] > 0.5
    assert report["special_sales_flagged_as_opportunity"] == 0

    path = tmp_path / "m.pkl"
    model.save(path)
    again = PriceModel.load(path)
    clean = scored[~scored["suspicious"]].head(5)
    assert (abs(again.predict_log_m2(clean) - model.predict_log_m2(clean)) < 1e-9).all()


def test_every_listing_gets_a_signal(synthetic_small):
    scored, _, _ = score(synthetic_small.head(1500), folds=3)
    assert scored["signal"].notna().all()
    assert scored["opportunity_score"].between(0, 100).all()
