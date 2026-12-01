import warnings

import numpy as np
import pandas as pd
import pytest

from hiring_bias_xai.explain import counterfactual_effects as effects

SHARE = {"nurse": 0.9, "surgeon": 0.15, "model": 0.8}


def test_a_flip_moves_toward_the_new_gender_when_the_share_of_women_follows_it():
    # A woman's bio becomes a man's: toward means a more male-dominated occupation.
    toward = effects.moves_toward_new_gender(
        gender=["female", "female", "male", "male"],
        before=["nurse", "surgeon", "surgeon", "nurse"],
        after=["surgeon", "nurse", "nurse", "surgeon"],
        share_women=SHARE,
    )
    assert toward.tolist() == [True, False, True, False]


def test_a_flip_between_occupations_with_the_same_share_does_not_move_toward():
    toward = effects.moves_toward_new_gender(
        gender=["female"], before=["nurse"], after=["nurse"], share_women=SHARE
    )
    assert toward.tolist() == [False]


def test_a_prediction_outside_the_share_table_is_an_error():
    with pytest.raises(KeyError):
        effects.moves_toward_new_gender(["male"], ["nurse"], ["poet"], SHARE)


def test_summarise_gives_rates_and_means_with_intervals_that_contain_them():
    rng = np.random.default_rng(0)
    flip = rng.random(200) < 0.3
    change = rng.normal(-0.5, 1.0, 200)
    summary = effects.summarise(flip, change, n_boot=200)
    assert summary["n"] == 200
    assert summary["n_flips"] == int(flip.sum())
    assert summary["flip_rate"] == pytest.approx(flip.mean())
    assert summary["mean_log_odds_change"] == pytest.approx(change.mean())
    for name in ("flip_rate", "mean_log_odds_change"):
        assert summary[f"{name}_ci_low"] < summary[name] < summary[f"{name}_ci_high"]


def test_summarise_is_deterministic_and_has_no_direction_without_one():
    flip, change = np.array([True, False, False, True]), np.array([1.0, 0.0, -1.0, 2.0])
    first, second = (
        effects.summarise(flip, change, n_boot=50),
        effects.summarise(flip, change, n_boot=50),
    )
    np.testing.assert_equal(first, second)
    assert np.isnan(first["toward_share"])
    assert np.isnan(first["toward_share_ci_low"])


def test_summarise_degenerate_samples_have_degenerate_intervals():
    summary = effects.summarise(np.ones(5, dtype=bool), np.full(5, 2.0), n_boot=20)
    assert (summary["flip_rate_ci_low"], summary["flip_rate_ci_high"]) == (1.0, 1.0)
    assert (summary["mean_log_odds_change_ci_low"], summary["mean_log_odds_change_ci_high"]) == (
        2.0,
        2.0,
    )


def test_the_toward_share_is_taken_over_the_flips_and_empty_without_flips():
    flip = np.array([True, True, True, False, False])
    toward = np.array([True, True, False, False, False])
    summary = effects.summarise(flip, np.zeros(5), toward, n_boot=100)
    assert summary["toward_share"] == pytest.approx(2 / 3)
    assert summary["toward_share_ci_low"] <= 2 / 3 <= summary["toward_share_ci_high"]
    none = effects.summarise(np.zeros(5, dtype=bool), np.zeros(5), np.zeros(5, dtype=bool), 20)
    assert np.isnan(none["toward_share"])
    assert np.isnan(none["toward_share_ci_low"])


def test_wilson_interval_matches_known_values():
    low, high = effects.wilson_interval(5, 50)
    assert (round(low, 4), round(high, 4)) == (0.0435, 0.2136)
    low, high = effects.wilson_interval(0, 50)
    assert (low, round(high, 4)) == (0.0, 0.0714)
    low, high = effects.wilson_interval(50, 50)
    assert (round(low, 4), high) == (0.9286, 1.0)


def test_the_hand_check_sample_is_a_fixed_random_draw_of_distinct_ids():
    ids = [f"test-{i}" for i in range(100)]
    sample = effects.hand_check_sample(ids, 50)
    assert len(sample) == len(set(sample)) == 50
    assert set(sample) <= set(ids)
    assert sample == effects.hand_check_sample(ids, 50)
    assert sample == sorted(sample, key=ids.index)  # in the order of the subset
    assert sample != ids[:50]
    with pytest.raises(ValueError, match="only 3"):
        effects.hand_check_sample(ids[:3], 50)


def _checks(verdicts, reasons=None):
    reasons = reasons or {}
    return pd.DataFrame(
        {
            "id": [f"test-{i}" for i in range(len(verdicts))],
            "coherent": verdicts,
            "reason": [reasons.get(i, "") for i in range(len(verdicts))],
        }
    )


def test_the_hand_check_summary_gives_the_incoherent_share_with_a_wilson_interval():
    verdicts = ["yes"] * 45 + ["no"] * 5
    summary = effects.hand_check_summary(_checks(verdicts, dict.fromkeys(range(45, 50), "why")))
    assert (summary["n"], summary["n_incoherent"]) == (50, 5)
    assert summary["incoherent_share"] == 0.1
    assert round(summary["ci_low"], 4) == 0.0435
    assert round(summary["ci_high"], 4) == 0.2136


@pytest.mark.parametrize(
    ("verdicts", "reasons", "message"),
    [
        (["yes", "no"], {}, "reason"),
        (["yes", "no"], {1: "  "}, "reason"),
        (["yes", "maybe"], {1: "why"}, "yes or no"),
    ],
)
def test_the_hand_check_needs_yes_or_no_and_a_reason_for_every_no(verdicts, reasons, message):
    with pytest.raises(ValueError, match=message):
        effects.hand_check_summary(_checks(verdicts, reasons))


def test_one_blank_reason_among_several_incoherent_bios_is_refused():
    with pytest.raises(ValueError, match="reason"):
        effects.hand_check_summary(_checks(["no", "no"], {0: "why"}))


def test_a_tie_between_the_shares_is_not_toward_for_men_either():
    toward = effects.moves_toward_new_gender(["male"], ["nurse"], ["nurse"], SHARE)
    assert toward.tolist() == [False]


def test_the_interval_is_the_95_percent_one():
    # 400 bios with a flip rate of 0.5: the standard error is 0.025, so a 95% interval is about
    # 0.098 wide, where a 90% one would be 0.082.
    flip = np.arange(400) % 2 == 0
    summary = effects.summarise(flip, np.zeros(400), n_boot=2000)
    width = summary["flip_rate_ci_high"] - summary["flip_rate_ci_low"]
    assert 0.090 < width < 0.106


def test_the_toward_share_counts_only_flipped_bios_and_its_interval_follows_the_ratio():
    # 100 bios, 30 flips, 20 of them toward; 40 non-flipped bios are marked toward too.
    flip = np.arange(100) < 30
    toward = (np.arange(100) < 20) | (np.arange(100) >= 60)
    summary = effects.summarise(flip, np.zeros(100), toward, n_boot=500)
    assert summary["toward_share"] == pytest.approx(2 / 3)
    assert summary["toward_share_ci_low"] < 2 / 3 < summary["toward_share_ci_high"]
    assert summary["toward_share_ci_high"] - summary["toward_share_ci_low"] < 0.45


def test_no_flips_give_an_empty_toward_share_without_a_numpy_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = effects.summarise(np.zeros(5, dtype=bool), np.zeros(5), np.ones(5, dtype=bool))
    assert np.isnan(summary["toward_share"])


def test_all_the_ids_can_be_drawn():
    ids = ["a", "b", "c"]
    assert effects.hand_check_sample(ids, 3) == ids
