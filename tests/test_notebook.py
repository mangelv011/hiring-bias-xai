import ast
import json
import re
from pathlib import Path

import pytest
from notebook_rules import hand_typed_numbers, prints, result_literals, result_reads, source

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "audit.ipynb"
RESULTS = ROOT / "results"

SECTIONS = [
    "Data",
    "Models and training",
    "The bias (F1)",
    "Local explanation: single decisions (F2)",
    "Global explanation: which words make the gap (F3)",
    "Checking the explanations (F5)",
    "Inside the model (F6)",
    "Mitigation",
    "LLM screener (F8)",
    "What I would do",
    "Limits",
]
FIGURES = {
    "The bias (F1)": ["f1_gap_vs_share.png"],
    "Global explanation: which words make the gap (F3)": ["f3_gap_words.png"],
    "Local explanation: single decisions (F2)": ["f2_shapley_cases.png"],
    "Checking the explanations (F5)": ["f5_explanation_checks.png"],
    "Inside the model (F6)": ["f6_probing.png"],
    "LLM screener (F8)": ["f8_llm_screener.png"],
}
IMPORTS = {"json", "pathlib", "pandas", "IPython", "matplotlib"}


@pytest.fixture(scope="module")
def nb():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _sections(nb):
    """The cells of each `## ` section, by the title on its first line."""
    sections, title = {}, None
    for cell in nb["cells"]:
        text = source(cell)
        if cell["cell_type"] == "markdown" and text.startswith("## "):
            title = text[3:].splitlines()[0].strip()
            sections[title] = []
        elif title:
            sections[title].append(cell)
    return sections


def _prose(nb):
    """Static Markdown text and every string literal of the code cells."""
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            yield source(cell)
        else:
            for node in ast.walk(ast.parse(source(cell))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    yield node.value


def test_the_sections_follow_the_questions_of_the_audit(nb):
    assert list(_sections(nb)) == SECTIONS


def test_no_number_in_prose_is_typed_by_hand(nb):
    assert hand_typed_numbers(nb) == []


def test_every_result_the_notebook_reads_exists(nb):
    names = result_reads(nb)
    assert names
    missing = [
        name
        for name in names
        if not (RESULTS / ("figures" if name.endswith(".png") else "") / name).is_file()
    ]
    assert missing == []


def test_each_section_shows_its_figures_in_order(nb):
    sections = _sections(nb)
    for title, cells in sections.items():
        shown = [name for name in result_reads({"cells": cells}) if name.endswith(".png")]
        assert shown == FIGURES.get(title, []), title


def test_prose_goes_through_markdown_not_print(nb):
    assert prints(nb) == []


def test_the_notebook_only_reads_results(nb):
    modules = set()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse(source(cell))):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                modules.add(node.module.split(".")[0])
    assert modules <= IMPORTS


def test_the_prose_is_in_the_first_person_and_names_no_course(nb):
    text = "\n".join(_prose(nb))
    assert not re.search(r"\b(we|our|us)\b", text, re.IGNORECASE)
    assert "Latin America" not in text
    assert not re.search(r"\b(course|professor|assignment)\b", text, re.IGNORECASE)


def test_it_is_committed_executed_once_top_to_bottom_with_its_outputs(nb):
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == list(range(1, len(code) + 1))
    assert all(c["outputs"] for c in code[1:])  # the first cell only sets up
    errors = [o for c in code for o in c["outputs"] if o["output_type"] == "error"]
    assert errors == []


def test_every_result_file_the_notebook_names_is_opened_by_a_reader(nb):
    assert set(result_literals(nb)) <= set(result_reads(nb))


def test_no_cell_writes_to_stderr(nb):
    streams = [
        o["name"]
        for c in nb["cells"]
        if c["cell_type"] == "code"
        for o in c["outputs"]
        if o["output_type"] == "stream"
    ]
    assert "stderr" not in streams


def test_it_is_a_short_tour(nb):
    assert 20 <= len(nb["cells"]) <= 30


def test_each_section_names_the_scripts_that_made_its_results_and_they_exist(nb):
    for title, cells in _sections(nb).items():
        if title in ("What I would do", "Limits"):
            continue
        scripts = re.findall(r"scripts/\w+/\w+\.py", "\n".join(source(c) for c in cells))
        assert scripts, title
        assert [s for s in scripts if not (ROOT / s).is_file()] == [], title


def test_the_models_section_plots_the_training_log(nb):
    cells = _sections(nb)["Models and training"]
    assert "training_log.csv" in result_reads({"cells": cells})


def test_the_weight_scrambling_result_is_read_from_stability(nb):
    cells = _sections(nb)["Checking the explanations (F5)"]
    assert any('"randomisation"' in source(c) for c in cells)


def test_the_limits_are_six_bullets(nb):
    limits = source(nb["cells"][-1])
    assert limits.startswith("## Limits")
    bullets = [line for line in limits.splitlines() if line.startswith("- ")]
    assert len(bullets) == 6


def _text(nb, title):
    return "\n".join(source(c) for c in _sections(nb)[title])


def test_the_f4_text_reads_the_direction_of_the_flips_from_the_results(nb):
    text = _text(nb, "Checking the explanations (F5)")
    assert "toward_share" in text
    assert "no extra reaction" not in text


def test_the_pooled_name_contrast_is_called_a_lead_and_its_limit_is_stated(nb):
    text = _text(nb, "LLM screener (F8)") + source(nb["cells"][-1])
    assert "lead" in text
    assert "cancel" in text


def test_the_training_plot_has_a_title_and_labels_the_epochs(nb):
    text = _text(nb, "Models and training")
    assert "suptitle(" in text
    assert 'xlabel="epoch"' in text


def test_the_limits_say_the_task_is_a_proxy_and_attribution_was_not_tried_with_gradients(nb):
    limits = " ".join(source(nb["cells"][-1]).split())
    assert "proxy for screening" in limits
    assert "gradient" in limits


def test_the_first_cell_says_it_is_a_results_viewer_and_points_to_the_script_table(nb):
    intro = source(nb["cells"][0])
    assert "results viewer" in intro
    assert "each stage is one script" in " ".join(intro.split())
    assert "docs/results.md#reproduce-every-result" in intro


def _all_text(nb):
    return "\n".join(source(c) for c in nb["cells"])


def _titled(nb, title):
    """The text of a section, with the Markdown cell that carries its title."""
    head = next(c for c in nb["cells"] if source(c).startswith(f"## {title}"))
    return source(head) + "\n" + _text(nb, title)


def test_the_first_cell_gives_a_short_answer_in_three_sentences(nb):
    intro = source(nb["cells"][0])
    answer = intro.split("**Short answer.**")[1].split("\n\n")[0]
    assert len(re.findall(r"[.!?](?:\s|$)", answer)) == 3
    assert "pronouns push scores towards the gender that usually holds a job" in answer


def test_the_notebook_says_what_i_would_do_before_the_limits(nb):
    text = _titled(nb, "What I would do")
    for who in ("model team", "compliance team"):
        assert who in text
    assert "LEACE" in text and "never word by word" in text


def test_the_notebook_defines_its_terms_where_it_first_uses_them(nb):
    assert "Macro-F1 is" in _titled(nb, "Models and training")
    bias = _titled(nb, "The bias (F1)")
    assert "overall shortlist gap" in bias and "root mean square" in bias
    assert "`[UNK]` is" in _titled(nb, "Checking the explanations (F5)")
    llm = _titled(nb, "LLM screener (F8)")
    assert "origin groups" in llm and "no name" in llm and "Spain" in llm


def test_every_figure_has_a_sentence_that_says_how_to_read_it(nb):
    text = _all_text(nb)
    for number in (1, 2, 3, 5, 6, 8):  # F4 and F7 left the report and the notebook
        assert f"To read F{number}:" in text, number
    for number in (4, 7):
        assert f"To read F{number}:" not in text, number


def test_the_notebook_has_no_f4_or_f7_image_and_no_patching(nb):
    text = _all_text(nb)
    for gone in ("f4_flip_rates", "f7_mitigation", "f6_probing_patching", "patching"):
        assert gone not in text.lower(), gone


def test_the_f2_section_shows_the_woman_only(nb):
    text = _text(nb, "Local explanation: single decisions (F2)")
    assert "women_in_male_dominated" in text
    assert "men_in_female_dominated" not in text


def test_the_stability_table_gives_the_rank_correlation_only(nb):
    text = _text(nb, "Checking the explanations (F5)")
    assert "top10_overlap" not in text
    assert "Top words shared" not in text


def test_the_mitigation_table_gives_the_interval_of_the_change_in_the_gap(nb):
    text = _text(nb, "Mitigation")
    assert "Change in gap vs (a)" in text


def test_the_notebook_reads_freeones_as_a_possible_trace(nb):
    text = " ".join(_all_text(nb).split())
    assert "may reflect the work or where the bio was published" in text
    assert "spurious" not in text
