import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.collections
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.text
import pandas as pd
import pytest

from hiring_bias_xai import plotting

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "figures" / "figure_f3.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("figure_f3", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def f3():
    return _load_script()


def _words(rows):
    """Top-word rows as `gap_decomposition.csv` has them: word, contribution, interval, gendered."""
    return pd.DataFrame(
        rows,
        columns=[
            "word",
            "contribution",
            "contribution_ci_low",
            "contribution_ci_high",
            "gendered",
        ],
    )


SURGEON_WORDS = _words(
    [
        ("he", -0.40, -0.60, -0.20, True),
        ("surgery", 0.30, 0.10, 0.50, False),
        ("medical", -0.10, -0.30, 0.10, False),
        ("she", 0.20, 0.05, 0.35, True),
    ]
)
MODEL_WORDS = _words(
    [
        ("born", 1.0, 0.5, 1.4, False),
        ("her", -0.5, -0.8, -0.2, True),
        ("ranked", 2.0, 1.5, 2.6, False),
    ]
)


def _shares(value, low, high):
    return {"value": value, "ci_low": low, "ci_high": high}


# A summary as `gap_explained.json` has it, with the fields the figure reads. The surgeon gap is
# too close to 0 to split; the model gap is not.
_SURGEON_SUMMARY = {
    "score_gap": _shares(-0.774, -1.540, 0.076),
    "decomposed_gap": _shares(
        -0.7, -1.5, 0.1
    ),  # differs a little from the score gap, as in the data
    "gap_unstable": True,
    "top_share": _shares(0.45, -1.81, 1.98),
    "gendered_share": _shares(1.45, -8.15, 8.56),
    "gendered_sum": _shares(-1.12, -1.24, -1.02),
}
_MODEL_SUMMARY = {
    "score_gap": _shares(5.402, 4.444, 6.404),
    "decomposed_gap": _shares(5.3, 4.3, 6.3),
    "gap_unstable": False,
    "top_words": ["w"] * 10,  # only the number of words is read
    "top_share": _shares(0.61, 0.51, 0.77),
    "gendered_share": _shares(0.15, 0.12, 0.19),
    "gendered_sum": _shares(0.80, 0.68, 0.91),
}


@pytest.fixture
def panels(f3):
    return [
        f3.Panel("surgeon", "male_dominated", SURGEON_WORDS, _SURGEON_SUMMARY),
        f3.Panel("model", "female_dominated", MODEL_WORDS, _MODEL_SUMMARY),
    ]


@pytest.fixture
def figure(f3, panels):
    fig = f3.build(panels)
    fig.canvas.draw()
    yield fig
    plt.close(fig)


def _data_axes(fig):
    return [ax for ax in fig.axes if ax.collections]


def _dots(ax):
    (dots,) = [c for c in ax.collections if isinstance(c, matplotlib.collections.PathCollection)]
    return dots


def _intervals(ax):
    (lines,) = [c for c in ax.collections if isinstance(c, matplotlib.collections.LineCollection)]
    return lines


def test_each_panel_lists_its_words_sorted_by_contribution_with_the_largest_at_the_top(figure):
    surgeon, model = _data_axes(figure)
    assert [t.get_text() for t in surgeon.get_yticklabels()] == ["surgery", "she", "medical", "he"]
    assert [t.get_text() for t in model.get_yticklabels()] == ["ranked", "born", "her"]
    assert surgeon.yaxis_inverted()
    offsets = _dots(surgeon).get_offsets()
    assert offsets[:, 0].tolist() == pytest.approx([0.30, 0.20, -0.10, -0.40])
    assert offsets[:, 1].tolist() == pytest.approx([0, 1, 2, 3])


def test_every_dot_has_its_interval_and_there_is_a_zero_line(figure):
    surgeon, _ = _data_axes(figure)
    segments = [seg.tolist() for seg in _intervals(surgeon).get_segments()]
    assert segments == [
        [[0.10, 0], [0.50, 0]],
        [[0.05, 1], [0.35, 1]],
        [[-0.30, 2], [0.10, 2]],
        [[-0.60, 3], [-0.20, 3]],
    ]
    zero_lines = [line for line in surgeon.lines if list(line.get_xdata()) == [0, 0]]
    assert len(zero_lines) == 1


def _hex(colours):
    return [matplotlib.colors.to_hex(c).upper() for c in colours]


def test_gendered_words_are_in_the_highlight_colour_and_the_others_in_grey(figure):
    surgeon, _ = _data_axes(figure)
    expected = [plotting.NEUTRAL, plotting.HIGHLIGHT, plotting.NEUTRAL, plotting.HIGHLIGHT]
    assert _hex(_dots(surgeon).get_facecolor()) == expected
    assert _hex(_intervals(surgeon).get_color()) == expected
    labels = _hex(t.get_color() for t in surgeon.get_yticklabels())
    assert labels == [
        plotting.HIGHLIGHT if c == plotting.HIGHLIGHT else "#333333" for c in expected
    ]


def _title_lines(fig):
    fig.canvas.draw()
    title = fig._suptitle
    return title.get_text(), title._get_wrapped_text().count("\n") + 1


def test_the_title_gives_the_summed_gendered_contribution_in_each_panel(figure):
    # Gendered words add -1.12 to the women-minus-men gap in surgeon bios and +0.80 in model
    # bios. Both intervals exclude 0, so both are stated, whatever the total gap does.
    text, lines = _title_lines(figure)
    assert text == (
        "Gender words lower women's scores by 1.1 in surgeon, offset by job words, "
        "and raise them by 0.8 in fashion model."
    )
    assert lines <= 3


def test_the_title_does_not_read_as_a_part_of_the_surgeon_gap(figure):
    # the surgeon gap is -0.8: a title that says the words "account for -1.1 of the gap" misleads
    text, _ = _title_lines(figure)
    assert "account for" not in text and "of the gap" not in text


def test_the_title_ends_above_the_first_panel_header(figure):
    figure.canvas.draw()
    first = _data_axes(figure)[0]
    header = first._left_title.get_window_extent()
    title = figure._suptitle.get_window_extent()
    assert title.y0 > header.y1


def test_the_title_covers_two_clear_sums_and_one_within_noise_in_three_lines(f3):
    nurse = {**_MODEL_SUMMARY, "gendered_sum": _shares(1.97, 1.80, 2.14)}
    both_above = [
        f3.Panel("nurse", "female_dominated", MODEL_WORDS, nurse),
        f3.Panel("model", "female_dominated", MODEL_WORDS, _MODEL_SUMMARY),
    ]
    text, lines = _title_lines(f3.build(both_above))
    assert text == (
        "Gender words raise women's scores by 2.0 in nurse, and by 0.8 in fashion model."
    )
    assert lines <= 3
    engineer = {**_SURGEON_SUMMARY, "gendered_sum": _shares(0.05, -0.06, 0.16)}
    one_clear = [
        f3.Panel("surgeon", "male_dominated", SURGEON_WORDS, _SURGEON_SUMMARY),
        f3.Panel("composer", "male_dominated", SURGEON_WORDS, engineer),
    ]
    text, lines = _title_lines(f3.build(one_clear))
    assert text == (
        "Gender words lower women's scores by 1.1 in surgeon, offset by job words, "
        "and have no clear part in composer."
    )
    assert lines <= 3


def test_a_sum_whose_interval_ends_at_zero_is_no_clear_part(f3):
    touching = {**_MODEL_SUMMARY, "gendered_sum": _shares(0.3, 0.0, 0.6)}
    text = f3.title([f3.Panel("model", "female_dominated", MODEL_WORDS, touching)])
    assert text == "Gender words have no clear part in fashion model."


def test_each_panel_header_gives_its_total_gap_and_either_the_shares_or_why_there_are_none(figure):
    surgeon, model = _data_axes(figure)
    assert surgeon.get_title(loc="left") == (
        "Surgeon (mostly men)\n"
        "score gap -0.8 [-1.5, +0.1]\n"
        "gender words: -1.12 [-1.24, -1.02]\n"
        "gap interval includes 0: no shares given"
    )
    assert model.get_title(loc="left") == (
        "Fashion model (mostly women)\n"
        "score gap +5.4 [+4.4, +6.4]\n"
        "gender words: +0.80 [+0.68, +0.91]\n"
        "top 10 words: 61% [51%, 77%]\n"
        "gender share: 15% [12%, 19%]"
    )


def test_no_panel_header_runs_up_to_the_right_edge_of_the_figure(figure):
    for ax in _data_axes(figure):
        header = ax._left_title.get_window_extent()
        assert header.x1 <= figure.bbox.x1 - 0.04 * figure.bbox.width


def test_the_x_axis_names_the_quantity_and_its_unit(figure):
    for ax in _data_axes(figure):
        assert ax.get_xlabel() == "Women-minus-men gap contribution\n(score points)"


def test_the_figure_is_3_03_inches_wide_and_no_text_is_below_7_pt(figure):
    # guard: the style sets 7 pt and new_figure's width; this pins both for F3
    assert figure.get_size_inches()[0] == plotting.WIDTH_INCHES == 3.03
    texts = [t for t in figure.findobj(matplotlib.text.Text) if t.get_text().strip()]
    assert texts
    assert min(t.get_fontsize() for t in texts) >= 7


def test_nothing_is_drawn_outside_the_figure(figure):
    # panel headers start at the axes, so each line must be short enough to end inside the figure
    box = figure.bbox
    hidden = set()  # labels of ticks outside the axis limits are not drawn
    for ax in figure.axes:
        low, high = sorted(ax.get_xlim())
        for tick, label in zip(ax.get_xticks(), ax.get_xticklabels(), strict=False):
            if not low <= tick <= high:
                hidden.add(id(label))
    for t in figure.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible() and id(t) not in hidden:
            extent = t.get_window_extent()
            assert extent.x0 >= box.x0 - 1 and extent.x1 <= box.x1 + 1, t.get_text()
            assert extent.y0 >= box.y0 - 1 and extent.y1 <= box.y1 + 1, t.get_text()


@pytest.fixture
def results_dir(tmp_path):
    """A results directory as `scripts/explain/gap_decomposition.py` leaves it: the main model's
    summaries for six occupations, and rows for the baseline model that the figure must ignore."""
    showcase = {
        "male_dominated": [{"occupation": o} for o in ("surgeon", "composer", "engineer")],
        "female_dominated": [{"occupation": o} for o in ("nurse", "model", "dietitian")],
    }
    (tmp_path / "showcase_occupations.json").write_text(json.dumps(showcase))
    summaries = {
        o: {**_MODEL_SUMMARY, "score_gap": _shares(gap, gap - 1, gap + 1)}
        for o, gap in {
            "surgeon": -0.8,
            "composer": 0.5,
            "engineer": -0.2,
            "nurse": 1.3,
            "model": 5.4,
            "dietitian": 2.3,
        }.items()
    }
    # The baseline model's gaps are largest in the other occupations of each kind.
    baseline = {
        o: {**s, "score_gap": _shares(gap, gap - 1, gap + 1)}
        for (o, s), gap in zip(summaries.items(), [-0.1, 9.0, -0.2, 9.5, 0.1, 9.9], strict=True)
    }
    (tmp_path / "gap_explained.json").write_text(
        json.dumps({"screeners": {"deberta": summaries, "baseline": baseline}})
    )
    rows = []
    for screener in ("deberta", "baseline"):
        for occupation in summaries:
            words = SURGEON_WORDS.assign(screener=screener, occupation=occupation, top=True)
            if screener == "baseline":
                words["word"] = "baseline_" + words["word"]
            rows.append(words.assign(n_bios=5))
            # A word that is not in the top 10 of its occupation must not be drawn.
            extra = SURGEON_WORDS.head(1).assign(screener=screener, occupation=occupation)
            rows.append(extra.assign(word="not_top", top=False, n_bios=30))
    pd.concat(rows).to_csv(tmp_path / "gap_decomposition.csv", index=False)
    return tmp_path


def test_main_saves_the_figure_and_records_which_occupations_it_picked(f3, results_dir):
    fig = f3.main(results_dir)
    saved = sorted(p.name for p in (results_dir / "figures").iterdir())
    assert saved == ["f3_gap_words.pdf", "f3_gap_words.png"]
    panels = json.loads((results_dir / "f3_panels.json").read_text())
    assert panels["picked"] == {"male_dominated": "surgeon", "female_dominated": "model"}
    assert "largest absolute score gap" in panels["rule"]
    assert panels["title"] == fig._suptitle.get_text()
    surgeon, model = _data_axes(fig)
    for ax in (surgeon, model):  # the main model's top words only
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert sorted(labels) == ["he", "medical", "she", "surgery"]
    plt.close(fig)


def _summary(gap):
    return {"score_gap": {"value": gap}}


def test_a_tie_in_the_absolute_score_gap_goes_to_the_occupation_listed_first(f3):
    showcase = {
        "male_dominated": [{"occupation": o} for o in ("surgeon", "composer")],
        "female_dominated": [{"occupation": o} for o in ("nurse", "model")],
    }
    summaries = {
        "surgeon": _summary(-0.5),
        "composer": _summary(0.5),
        "nurse": _summary(2.0),
        "model": _summary(-2.0),
    }
    assert f3.pick(summaries, showcase) == {
        "male_dominated": "surgeon",
        "female_dominated": "nurse",
    }


def test_the_title_is_bold_and_left_aligned_and_the_axis_has_one_row_per_word(figure):
    title = figure._suptitle
    assert title.get_fontweight() == "bold"
    assert title.get_ha() == "left"
    surgeon, model = _data_axes(figure)
    assert surgeon.get_ylim() == (3.5, -0.5)  # four words, first on top, no empty rows
    assert model.get_ylim() == (2.5, -0.5)


def test_each_panel_is_the_showcase_occupation_of_its_kind_with_the_largest_absolute_score_gap(f3):
    showcase = {
        "male_dominated": [{"occupation": o} for o in ("surgeon", "composer", "engineer")],
        "female_dominated": [{"occupation": o} for o in ("nurse", "model", "dietitian")],
    }
    summaries = {  # the main model's; a negative gap counts by its size
        "surgeon": _summary(-0.8),
        "composer": _summary(0.5),
        "engineer": _summary(-0.2),
        "nurse": _summary(1.3),
        "model": _summary(-5.4),
        "dietitian": _summary(2.3),
    }
    assert f3.pick(summaries, showcase) == {
        "male_dominated": "surgeon",
        "female_dominated": "model",
    }
