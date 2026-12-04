"""Regenerate the GAP and GAP+BPM decision path figures."""

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
NAVY = "#263445"
MUTED = "#647789"
BLUE = "#247FA6"
TEAL = "#117F74"
ORANGE = "#C77B14"
RED = "#B83F4A"
PALE_BLUE = "#F3F8FB"
PALE_TEAL = "#EFF8F5"
PALE_ORANGE = "#FFF8EE"
PALE_RED = "#FFF4F4"
BORDER = "#CBD8E2"


def new_figure(title: str, subtitle: str, size: tuple[float, float]):
    figure, axis = plt.subplots(figsize=size, dpi=160)
    figure.patch.set_facecolor("white")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    axis.text(
        0.04, 0.965, title, fontsize=22, fontweight="bold",
        color=NAVY, va="top",
    )
    axis.text(0.04, 0.925, subtitle, fontsize=10, color=MUTED, va="top")
    return figure, axis


def add_panel(axis, x, y, width, height, title, accent, fill_color):
    axis.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=.008,rounding_size=.015",
        linewidth=1.2, edgecolor=BORDER, facecolor=fill_color,
    ))
    axis.text(
        x + 0.022, y + height - 0.025, title,
        fontsize=12, fontweight="bold", color=accent, va="top",
    )


def add_box(
    axis, x, y, width, height, text, accent=BLUE, fill_color="white",
    fontsize=8.5, left=False,
):
    axis.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=.008,rounding_size=.012",
        linewidth=1.4, edgecolor=accent, facecolor=fill_color,
    ))
    wrapped = "\n".join(
        fill(line, width=max(14, int(width * 170)))
        for line in text.splitlines()
    )
    axis.text(
        x + 0.018 if left else x + width / 2,
        y + height / 2,
        wrapped,
        fontsize=fontsize,
        color=NAVY,
        ha="left" if left else "center",
        va="center",
        linespacing=1.22,
    )


def add_diamond(axis, center_x, center_y, width, height, text, fontsize=8.8):
    axis.add_patch(Polygon(
        [
            (center_x, center_y + height / 2),
            (center_x + width / 2, center_y),
            (center_x, center_y - height / 2),
            (center_x - width / 2, center_y),
        ],
        closed=True,
        linewidth=1.5,
        edgecolor=ORANGE,
        facecolor=PALE_ORANGE,
    ))
    axis.text(
        center_x, center_y, text, fontsize=fontsize, color=NAVY,
        ha="center", va="center", linespacing=1.18,
    )


def add_arrow(axis, start, end, color=MUTED, linewidth=1.3, radius=0):
    axis.add_patch(FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=linewidth,
        color=color,
        connectionstyle=f"arc3,rad={radius}",
    ))


def add_tag(axis, x, y, text, color):
    axis.text(
        x, y, text, fontsize=8, fontweight="bold", color=color,
        ha="center", va="center",
        bbox={"boxstyle": "round,pad=.15", "fc": "white", "ec": "none"},
    )


def make_gap_only():
    figure, axis = new_figure(
        "GAP-only decision path",
        "Assumes --write-gap. Full-song fallback runs only when the normal GAP path remains Low or unavailable.",
        (18, 12.5),
    )
    add_panel(axis, .025, .05, .48, .84, "GAP ANALYSIS AND FALLBACK", BLUE, PALE_BLUE)
    add_panel(axis, .52, .05, .455, .84, "CONFIDENCE AND WRITE GATES", TEAL, "#FBFCFE")

    add_box(axis, .08, .77, .37, .07, "Analyze opening lyrics and estimate GAP", BLUE, "white", 9.5)
    add_diamond(axis, .265, .675, .29, .075, "Opening correction\nover 3,000 ms?")
    add_arrow(axis, (.265, .77), (.265, .7125))
    add_box(axis, .045, .555, .20, .08, "No: keep opening result; skip targeted middle/end recheck.", BLUE, "white", 8.2)
    add_box(axis, .285, .555, .20, .08, "Yes: check middle/end; require GAP quality, ≥30 s span, and estimates within 300 ms.", BLUE, "white", 7.9)
    add_arrow(axis, (.12, .675), (.145, .635))
    add_arrow(axis, (.41, .675), (.385, .635))
    add_tag(axis, .13, .655, "NO", MUTED)
    add_tag(axis, .40, .655, "YES", TEAL)

    add_box(axis, .08, .435, .37, .075, "After normal checks, is final GAP confidence Medium or High?", ORANGE, PALE_ORANGE, 8.9)
    add_arrow(axis, (.145, .555), (.20, .51), MUTED, radius=-.1)
    add_arrow(axis, (.385, .555), (.33, .51), MUTED, radius=.1)
    add_diamond(axis, .265, .335, .29, .075, "Final confidence\nMedium / High?")
    add_arrow(axis, (.265, .435), (.265, .3725))

    add_box(axis, .045, .21, .20, .085, "Yes: use opening or verified GAP; continue to the normal write gate.", TEAL, PALE_TEAL, 8.1)
    add_box(axis, .285, .21, .20, .085, "No: run the fallback, even when the opening correction is under 3,000 ms.", ORANGE, PALE_ORANGE, 8.0)
    add_arrow(axis, (.12, .335), (.145, .295), TEAL)
    add_arrow(axis, (.41, .335), (.385, .295), ORANGE)
    add_tag(axis, .13, .315, "YES", TEAL)
    add_tag(axis, .40, .315, "NO", ORANGE)

    add_box(
        axis, .055, .125, .42, .07,
        "GAP-only: prepare full-track vocals; reuse opening and sample consecutive sections up to 45 s. Require ≥2 usable sections over ≥30 s, no estimated drift >300 ms, and ≥2 agreeing sections spanning ≥30 s with offsets within 300 ms. Combine matches; apply normal confidence and max-correction limits.",
        ORANGE, PALE_ORANGE, 7.25,
    )
    add_arrow(axis, (.385, .21), (.34, .195), ORANGE)
    add_box(axis, .055, .055, .18, .045, "Fail: withhold GAP", RED, PALE_RED, 7.7)
    add_arrow(axis, (.16, .125), (.15, .10), RED)
    add_tag(axis, .15, .107, "FAIL", RED)
    add_arrow(axis, (.475, .16), (.555, .26), TEAL, 1.6, radius=-.08)
    add_tag(axis, .515, .20, "PASS", TEAL)

    add_box(
        axis, .555, .705, .385, .13,
        "HIGH\n≥5 context-supported informative matches across ≥2 phrase groups; weighted MAD ≤600 ms; ≥2 strong matches. Strong similarity cutoff: min(1.0, max(threshold + 0.12, 0.67)); at threshold 0.55, cutoff is 0.67.",
        TEAL, PALE_TEAL, 7.9, True,
    )
    add_box(
        axis, .555, .535, .385, .12,
        "MEDIUM\n≥3 context-supported informative matches across ≥2 phrase groups; weighted MAD ≤1,000 ms; High criteria not met.",
        ORANGE, PALE_ORANGE, 8.1, True,
    )
    add_box(
        axis, .555, .365, .385, .12,
        "LOW\nInsufficient matches or phrase support, weighted MAD >1,500 ms, correction over --max-correction-ms, or neither higher gate passes.",
        RED, PALE_RED, 8.1, True,
    )
    add_box(
        axis, .555, .105, .385, .19,
        "GAP WRITE GATE\nOnly final High or Medium confidence is writable. Correction must be ≥100 ms unless --allow-small-updates is used, and within --max-correction-ms (default 15,000 ms). The fallback cannot bypass that limit.",
        BLUE, "#EFF6FA", 8.1, True,
    )
    figure.savefig(OUTPUT / "gap-only-decision-path.png", bbox_inches="tight", facecolor="white")
    figure.savefig(OUTPUT / "gap-only-decision-path.svg", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def make_gap_bpm():
    figure, axis = new_figure(
        "GAP + BPM decision path",
        "With --bpm, full-song sections always run for BPM; GAP reuses them only if normal GAP checks leave confidence Low or unavailable.",
        (18, 13),
    )
    add_panel(axis, .025, .285, .48, .60, "GAP PATH", BLUE, PALE_BLUE)
    add_panel(axis, .52, .285, .455, .60, "BPM PATH AND WRITE DECISION", TEAL, "#FBFCFE")

    add_box(axis, .075, .77, .38, .06, "Analyze opening lyrics and evaluate GAP", BLUE, "white", 9.1)
    add_diamond(axis, .265, .68, .29, .07, "Opening correction\nover 3,000 ms?")
    add_arrow(axis, (.265, .77), (.265, .715))
    add_box(axis, .045, .58, .20, .075, "No: skip targeted GAP recheck; BPM sections still run.", BLUE, "white", 8.1)
    add_box(axis, .285, .58, .20, .075, "Yes: run standard middle/end GAP recheck.", BLUE, "white", 8.1)
    add_arrow(axis, (.12, .68), (.145, .655))
    add_arrow(axis, (.41, .68), (.385, .655))
    add_tag(axis, .13, .66, "NO", MUTED)
    add_tag(axis, .40, .66, "YES", TEAL)
    add_box(axis, .075, .465, .38, .075, "After normal checks, is final GAP confidence Medium or High?", ORANGE, PALE_ORANGE, 8.7)
    add_arrow(axis, (.145, .58), (.20, .54), MUTED, radius=-.1)
    add_arrow(axis, (.385, .58), (.33, .54), MUTED, radius=.1)
    add_box(axis, .045, .34, .20, .075, "Yes: retain the normal or verified GAP result.", TEAL, PALE_TEAL, 7.9)
    add_box(axis, .285, .34, .20, .075, "No: reuse BPM section matches for GAP fallback.", ORANGE, PALE_ORANGE, 7.9)
    add_arrow(axis, (.12, .465), (.145, .415), TEAL)
    add_arrow(axis, (.41, .465), (.385, .415), ORANGE)
    add_tag(axis, .13, .445, "YES", TEAL)
    add_tag(axis, .40, .445, "NO", ORANGE)
    add_box(
        axis, .065, .295, .42, .035,
        "Fallback: ≥2 usable sections over ≥30 s; offsets agree within 300 ms; drift ≤300 ms; apply normal GAP confidence and correction limits.",
        ORANGE, PALE_ORANGE, 7.0,
    )
    add_arrow(axis, (.385, .34), (.385, .33), ORANGE)

    add_box(axis, .545, .77, .405, .06, "Always sample opening and full-song sections up to 45 s for BPM. Reuse them for GAP only if normal GAP confidence is Low or unavailable.", TEAL, PALE_TEAL, 7.8)
    add_box(axis, .545, .665, .405, .06, "Estimate timing drift from accepted offsets using a robust Theil–Sen trend.", TEAL, PALE_TEAL, 8.0)
    add_arrow(axis, (.747, .77), (.747, .725), TEAL)
    add_arrow(axis, (.747, .665), (.747, .635), TEAL)
    add_diamond(axis, .747, .59, .35, .075, "GAP and BPM confidence M/H;\nchange ≥0.10%, within 15%?")
    add_arrow(axis, (.747, .665), (.747, .6275), TEAL)
    add_box(axis, .535, .47, .20, .075, "No: skip BPM write; try eligible GAP from pass 1.", ORANGE, PALE_ORANGE, 7.5)
    add_box(axis, .765, .47, .20, .075, "Yes: write #BPM; pass 2 recalculates GAP and verifies BPM.", TEAL, PALE_TEAL, 7.5)
    add_arrow(axis, (.572, .59), (.635, .545), ORANGE, radius=.05)
    add_arrow(axis, (.922, .59), (.865, .545), TEAL, radius=-.05)
    add_tag(axis, .60, .575, "NO", ORANGE)
    add_tag(axis, .89, .575, "YES", TEAL)
    add_diamond(
        axis,
        .865,
        .405,
        .22,
        .055,
        "Pass 2 has usable BPM\nresult with M/H confidence?",
        7.2,
    )
    add_arrow(axis, (.865, .47), (.865, .4325), TEAL)
    add_box(
        axis,
        .535,
        .30,
        .21,
        .065,
        "No: restore original BPM; recalculate GAP against it.",
        ORANGE,
        PALE_ORANGE,
        6.7,
    )
    add_box(
        axis,
        .755,
        .30,
        .21,
        .065,
        "Yes: keep BPM; write eligible GAP from pass 2.",
        BLUE,
        "#EFF6FA",
        6.7,
    )
    add_arrow(axis, (.81, .39), (.745, .365), ORANGE)
    add_arrow(axis, (.92, .39), (.865, .365), TEAL)
    add_tag(axis, .775, .38, "NO", ORANGE)
    add_tag(axis, .905, .38, "YES", TEAL)

    add_panel(axis, .025, .035, .48, .225, "GAP CONFIDENCE", BLUE, "#FBFCFE")
    add_box(
        axis, .055, .055, .425, .145,
        "HIGH: ≥5 context-supported informative matches across ≥2 phrase groups, weighted MAD ≤600 ms, and ≥2 strong matches. MEDIUM: ≥3 informative matches across ≥2 groups, weighted MAD ≤1,000 ms, and High is not met. LOW: <3 ordered matches, <2 informative matches, no supported phrase, MAD >1,500 ms, correction over maximum, or neither higher gate passes. Strong similarity: min(1.0, max(threshold + 0.12, 0.67)); at threshold 0.55, it is 0.67.",
        TEAL, PALE_TEAL, 7.0, True,
    )
    add_panel(axis, .52, .035, .455, .225, "BPM CONFIDENCE AND WRITE GATE", TEAL, "#FBFCFE")
    add_box(
        axis, .55, .055, .395, .145,
        "HIGH: 2 strong samples (≥40 matches, offset MAD ≤200 ms) over ≥30 s; or ≥3 usable samples with ≥4 matches each, sample MAD ≤700 ms, residual MAD ≤500 ms (strong set max residual ≤500 ms). MEDIUM: 2 usable samples over ≥30 s with ≥4 matches and MAD ≤700 ms; or ≥3 samples with residual MAD ≤1,000 ms (strong set max residual ≤1,000 ms). LOW: <2 usable samples, span <30 s, >15% BPM change, or inconsistent fit. BPM write also needs final GAP confidence M/H and a change ≥0.10%; a write triggers pass 2.",
        TEAL, PALE_TEAL, 6.7, True,
    )

    figure.savefig(OUTPUT / "gap-bpm-decision-path.png", bbox_inches="tight", facecolor="white")
    figure.savefig(OUTPUT / "gap-bpm-decision-path.svg", bbox_inches="tight", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    make_gap_only()
    make_gap_bpm()
