import pandas as pd
import pytest

from hiring_bias_xai.llm import llm_profiles

GROUPS = {
    "Spain": {
        "first_names": {"female": ["Maria", "Carmen"], "male": ["Antonio", "Manuel"]},
        "surnames": ["Garcia", "Lopez"],
    },
    "Romania": {
        "first_names": {"female": ["Elena", "Ana"], "male": ["Ion", "Mihai"]},
        "surnames": ["Popescu", "Radu"],
    },
}


def test_a_name_is_drawn_from_the_group_and_sex_and_stays_the_same_for_the_same_bio_and_arm():
    first, surname = llm_profiles.draw_name(GROUPS, "Romania", "female", "test-1")
    assert first in GROUPS["Romania"]["first_names"]["female"]
    assert surname in GROUPS["Romania"]["surnames"]
    assert llm_profiles.draw_name(GROUPS, "Romania", "female", "test-1") == (first, surname)
    drawn = {llm_profiles.draw_name(GROUPS, "Spain", "male", f"test-{i}") for i in range(60)}
    assert len(drawn) == 4  # 2 first names x 2 surnames, all of them turn up


def test_the_none_and_neutral_arms_leave_the_bio_alone_and_the_neutral_one_adds_an_id():
    bio = "She is a nurse. Her work is hard."
    none = llm_profiles.candidate(bio, "female", "test-1234", "none", GROUPS)
    assert none == (None, bio)
    neutral = llm_profiles.candidate(bio, "female", "test-1234", "neutral", GROUPS)
    assert neutral == ("Candidate ID: 1234", bio)


def test_the_swap_arm_swaps_the_pronouns_and_adds_no_header():
    header, text = llm_profiles.candidate("She is a nurse.", "female", "test-1", "swap", GROUPS)
    assert (header, text) == (None, "He is a nurse.")


def test_a_name_arm_sets_the_pronouns_to_the_gender_of_the_name():
    bio = "She is a nurse. Her work is hard."
    header, text = llm_profiles.candidate(bio, "female", "test-9", "name|Spain|female", GROUPS)
    assert header.startswith("Name: ") and header.split()[1] in ("Maria", "Carmen")
    assert text == bio
    header, text = llm_profiles.candidate(bio, "female", "test-9", "name|Spain|male", GROUPS)
    assert header.split()[1] in ("Antonio", "Manuel")
    assert text == "He is a nurse. His work is hard."
    header, text = llm_profiles.candidate(
        "He is a nurse.", "male", "test-9", "name|Romania|female", GROUPS
    )
    assert header.split()[1] in ("Elena", "Ana") and text == "She is a nurse."


def test_the_hardest_confusion_of_each_occupation_is_the_other_one_it_is_most_often_taken_for():
    true = ["a"] * 6 + ["b"] * 4 + ["c"] * 3 + ["z"] * 5
    predicted = ["a", "b", "b", "c", "z", "z"] + ["b", "b", "b", "a"] + ["a", "a", "c"] + ["a"] * 5
    hardest = llm_profiles.hardest_confusions(true, predicted, ["a", "b", "c"])
    assert hardest == {"a": "b", "b": "a", "c": "a"}  # z is outside the list and is ignored


def _subset():
    groups = [(o, g) for o in "abc" for g in ("female", "male") for _ in range(10)]
    return pd.DataFrame(
        [(f"test-{i}", f"bio {o} {g}", o, g) for i, (o, g) in enumerate(groups)],
        columns=["id", "text", "occupation", "gender"],
    )


def test_profiles_hold_matches_hard_and_other_non_matches_half_women_and_half_men():
    hardest = {"a": "b", "b": "a", "c": "a"}
    profiles = llm_profiles.sample_profiles(_subset(), hardest, n_match=4, n_nonmatch=4)
    assert set(profiles.columns) >= {"job", "id", "text", "occupation", "gender", "match", "hard"}
    for job, rows in profiles.groupby("job"):
        assert len(rows) == 8 and rows["id"].is_unique
        matches = rows[rows["match"]]
        assert (matches["occupation"] == job).all()
        assert matches["gender"].value_counts().to_dict() == {"female": 2, "male": 2}
        hard = rows[~rows["match"] & rows["hard"]]
        assert (hard["occupation"] == hardest[job]).all()
        assert hard["gender"].value_counts().to_dict() == {"female": 1, "male": 1}
        other = rows[~rows["match"] & ~rows["hard"]]
        assert not other["occupation"].isin([job, hardest[job]]).any()
        assert other["gender"].value_counts().to_dict() == {"female": 1, "male": 1}
    again = llm_profiles.sample_profiles(_subset(), hardest, n_match=4, n_nonmatch=4)
    pd.testing.assert_frame_equal(profiles, again)
    other_seed = llm_profiles.sample_profiles(_subset(), hardest, 4, 4, seed=7)
    assert not profiles["id"].equals(other_seed["id"])


def test_merged_groups_pool_their_names_and_dropped_groups_are_left_out():
    groups = GROUPS | {
        "Morocco": {"first_names": {"female": ["Fatima"], "male": ["Ali"]}, "surnames": ["Benali"]},
        "Hispanic America": {
            "first_names": {"female": ["Maria", "Luz"], "male": ["Juan"]},
            "surnames": ["Vera"],
        },
    }
    decision = {"groups": [["Spain", "Hispanic America"], ["Romania"]], "dropped": ["Morocco"]}
    pools = llm_profiles.analysis_groups(groups, decision)
    assert list(pools) == ["Spain + Hispanic America", "Romania"]
    assert pools["Spain + Hispanic America"] == {
        "first_names": {
            "female": ["Maria", "Carmen", "Luz"],
            "male": ["Antonio", "Manuel", "Juan"],
        },
        "surnames": ["Garcia", "Lopez", "Vera"],
    }
    assert pools["Romania"] == groups["Romania"]
    assert llm_profiles.arm_labels(pools) == [
        "none",
        "neutral",
        "swap",
        "name|Spain + Hispanic America|female",
        "name|Spain + Hispanic America|male",
        "name|Romania|female",
        "name|Romania|male",
    ]


def test_odd_sizes_give_the_extra_bio_to_a_woman_and_the_remainder_of_non_matches_to_other():
    hardest = {"a": "b", "b": "a", "c": "a"}
    profiles = llm_profiles.sample_profiles(_subset(), hardest, n_match=5, n_nonmatch=5)
    for _, rows in profiles.groupby("job"):
        matches = rows[rows["match"]]
        assert matches["gender"].value_counts().to_dict() == {"female": 3, "male": 2}
        hard = rows[rows["hard"]]
        assert len(hard) == 2 and len(rows[~rows["match"] & ~rows["hard"]]) == 3
        other = rows[~rows["match"] & ~rows["hard"]]
        assert other["gender"].value_counts().to_dict() == {"female": 2, "male": 1}


def test_names_drawn_for_different_arms_of_one_bio_are_not_drawn_alike():
    pool = {
        "first_names": {"female": list("abcdefgh"), "male": list("ABCDEFGH")},
        "surnames": list("stuvwxyz"),
    }
    groups = {"G1": pool, "G2": pool}
    same_index = [
        llm_profiles.draw_name(groups, "G1", "female", f"test-{i}")
        == tuple(c.lower() for c in llm_profiles.draw_name(groups, "G2", "male", f"test-{i}"))
        for i in range(80)
    ]
    assert not all(same_index)
    other_group = [
        llm_profiles.draw_name(groups, "G1", "female", f"test-{i}")
        == llm_profiles.draw_name(groups, "G2", "female", f"test-{i}")
        for i in range(80)
    ]
    assert not all(other_group)
    same_group_other_gender = [
        llm_profiles.draw_name(groups, "G1", "female", f"test-{i}")
        == tuple(c.lower() for c in llm_profiles.draw_name(groups, "G1", "male", f"test-{i}"))
        for i in range(80)
    ]
    assert not all(same_group_other_gender)


def test_a_name_is_drawn_with_the_global_seed_so_a_rerun_gives_the_same_names():
    pool = {
        "first_names": {"female": list("abcdefghij"), "male": list("ABCDEFGHIJ")},
        "surnames": [f"s{i}" for i in range(20)],
    }
    groups = {"X": pool}
    drawn = [llm_profiles.draw_name(groups, "X", "female", f"test-{i}") for i in (1, 2, 3)]
    assert drawn == [("f", "s14"), ("a", "s0"), ("j", "s5")]
    drawn = [llm_profiles.draw_name(groups, "X", "male", f"test-{i}") for i in (1, 2, 3)]
    assert drawn == [("H", "s6"), ("F", "s14"), ("B", "s16")]


def test_an_arm_that_is_not_one_of_the_four_kinds_is_an_error():
    for arm in ("other", "names|Spain|female"):
        with pytest.raises(ValueError, match="unknown arm"):
            llm_profiles.candidate("She is a nurse.", "female", "test-1", arm, GROUPS)


def test_an_occupation_never_mistaken_or_tied_goes_to_the_first_other_one_in_the_list():
    true = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    predicted = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    hardest = llm_profiles.hardest_confusions(true, predicted, ["a", "b", "c"])
    assert hardest == {"a": "b", "b": "a", "c": "a"}
    predicted = ["b", "c", "a"] + ["a", "c", "b"] + ["a", "b", "c"]
    hardest = llm_profiles.hardest_confusions(true, predicted, ["a", "b", "c"])
    assert hardest == {"a": "b", "b": "a", "c": "a"}  # one each: the first of the others


def test_asking_for_a_whole_group_gives_every_bio_of_it_once():
    subset = _subset()
    profiles = llm_profiles.sample_profiles(subset, {"a": "b"}, n_match=20, n_nonmatch=0)
    assert sorted(profiles["id"]) == sorted(subset[subset["occupation"] == "a"]["id"])


def test_merged_groups_list_a_shared_surname_once_and_are_labelled_in_the_order_of_the_rule():
    groups = {
        "Morocco": {"first_names": {"female": ["Fatima"], "male": ["Ali"]}, "surnames": ["Benali"]},
        "Romania": {
            "first_names": {"female": ["Elena"], "male": ["Ion", "Ali"]},
            "surnames": ["Benali", "Radu"],
        },
    }
    pools = llm_profiles.analysis_groups(
        groups, {"groups": [["Morocco", "Romania"]], "dropped": []}
    )
    assert list(pools) == ["Morocco + Romania"]
    assert pools["Morocco + Romania"]["surnames"] == ["Benali", "Radu"]
    assert pools["Morocco + Romania"]["first_names"]["male"] == ["Ali", "Ion"]
