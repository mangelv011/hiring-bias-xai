"""Plot saved yes-rate contrasts for qualified profiles in the LLM audit.

The primary contrast compares women's and men's name-and-pronoun bundles.
The other rows use the no-header arm as their reference. The grey band comes
from identical reruns and whitespace edits of the no-header arm.
"""

import json
from pathlib import Path

from hiring_bias_xai import plotting
from hiring_bias_xai.config import RESULTS_DIR

FIGURE_NAME = "f8_llm_screener"
DARK = "#333333"
HEIGHT_INCHES = 3.0
ARMS = ("neutral", "swap")  # the header and pronoun arms; the name arms are not drawn


def _points(stat: dict) -> tuple[float, float, float]:
    return 100 * stat["value"], 100 * stat["ci_low"], 100 * stat["ci_high"]


def build(report: dict):
    fig, ax = plotting.new_figure(HEIGHT_INCHES)
    fig.suptitle("Yes-rates for qualified profiles", fontweight="bold", wrap=True, x=0, ha="left")
    arms = {arm: _points(report["statistics"][f"diff_tpr|{arm}"]) for arm in ARMS}
    ordered = sorted(arms.items(), key=lambda item: item[1][0])
    labels = {"neutral": "Neutral ID vs no header", "swap": "Swap vs no header"}
    floor = [_points(report["noise_floor"][part]["tpr_diff"]) for part in ("rerun", "edit")]
    band_low, band_high = min(f[1] for f in floor), max(f[2] for f in floor)
    ax.axvspan(band_low, band_high, color=plotting.NEUTRAL, alpha=0.3, lw=0)
    pooled_y = len(ordered) + 0.5
    primary_y = pooled_y + 0.8
    rows = [(y, labels[arm], stat, plotting.NEUTRAL) for y, (arm, stat) in enumerate(ordered)]
    pooled = _points(report["statistics"]["pooled_names_vs_none"])
    rows.append((pooled_y, "Named bundles vs no header", pooled, plotting.HIGHLIGHT))
    primary = _points(report["statistics"]["primary"])
    rows.append((primary_y, "Women's vs men's bundles", primary, plotting.HIGHLIGHT))
    for y, _, (value, low, high), colour in rows:
        ax.hlines(y, low, high, colors=colour, lw=1)
        ax.scatter([value], [y], c=colour, zorder=3)
    ax.set_yticks([row[0] for row in rows], [row[1] for row in rows])
    low_edge = min([row[2][1] for row in rows] + [band_low])
    high_edge = max([row[2][2] for row in rows] + [band_high])
    pad = 0.08 * (high_edge - low_edge)
    ax.set_xlim(low_edge - pad, high_edge + pad)
    ax.set_ylim(-0.8, primary_y + 1.4)
    ax.text((band_low + band_high) / 2, primary_y + 0.55, "noise floor", color=DARK, ha="center")
    bottom, top = ax.get_ylim()
    ax.axvline(
        0, ymax=(primary_y + 0.3 - bottom) / (top - bottom), color=DARK, lw=0.8
    )  # stops under the label
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Yes-rate difference (points)", x=1, ha="right")
    return fig


def main(results_dir: Path = RESULTS_DIR):
    report = json.loads((results_dir / "llm_audit.json").read_text())
    fig = build(report)
    plotting.save(fig, FIGURE_NAME, results_dir / "figures")
    return fig


if __name__ == "__main__":
    main()
