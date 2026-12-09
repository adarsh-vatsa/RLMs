# /// script
# requires-python = ">=3.13"
# dependencies = ["matplotlib", "transformers", "jinja2"]
# ///
"""Draw the paper's figures into figure1.pdf to figure5.pdf: four from the suite results, and a diagram.

Run from anywhere: uv run aaai-2027/figures/figures.py
Figure 3 rebuilds a truncated prompt with the served model's tokenizer, which it downloads if not cached.
Ghostscript (gs) must be on the PATH: it converts each figure's text to outlines.
"""

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from aa_lcr.adapter import solver_task  # noqa: E402
from aa_lcr.dataset import DEFAULT_DOCUMENTS_ROOT, DEFAULT_QUESTIONS_CSV, load_documents, load_questions  # noqa: E402
from execution.tokens import chat_token_count, truncate_prompt  # noqa: E402

SUITES = REPO / "benchmark_artifacts"
MRCR = SUITES / "mrcr_v2/suites/20261029"
AA_LCR = SUITES / "aa_lcr/suites/20261029"
# Figure 3's question: six documents, the median, and at 64K each policy keeps the documents it usually does.
EXAMPLE = "aa_lcr_019"
TOKENIZER = "Qwen/Qwen3.6-35B-A3B"
TOKENIZER_REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"

PANELS = [
    ("AA-LCR, accuracy", SUITES / "aa_lcr/suites/20261029/results-gpt-5.6-luna.csv", "accuracy"),
    ("MRCR v2, exact match", MRCR / "results.csv", "exact match"),
    ("LongBench-v2, accuracy", SUITES / "longbench_v2/suites/20261029/results.csv", "accuracy"),
]
WINDOW_LABELS = {32768: "32K", 65536: "64K", 81920: "80K", 131072: "128K", 262144: "262K"}
CONVERSATIONS = ["133K", "267K", "533K", "1.06M"]

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Base condition name: legend label, colour, marker, line style; drawn in this order, bottom to top.
STYLE = {
    "middle": ("Middle truncation", "#52514e", "s", "-"),
    "position": ("Position", "#1baf7a", "^", "-"),
    "position_recipe": ("Position recipe", "#1baf7a", "^", "--"),
    "bm25": ("BM25", "#eb6834", "D", "-"),
    "bm25_recipe": ("BM25 recipe", "#eb6834", "D", "--"),
    "upgraded": ("Fusion recipe", "#2a78d6", "o", "-"),
    "oracle": ("Oracle", INK, "*", ":"),
}
FULL_STYLE = dict(color=INK, lw=0.8, ls=(0, (4, 2)), marker="P", ms=5.5, mec="white", mew=0.6)


def line_style(base):
    _, color, marker, ls = STYLE[base]
    # The controls keep their ranking's colour and marker, dashed and with open markers.
    control = ls == "--"
    return dict(color=color, ls=ls, lw=1.2, marker=marker, ms=6.5 if marker == "*" else 4.5,
                mfc="white" if control else color, mec=color if control else "white", mew=0.9 if control else 0.6)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def style_axes(ax):
    ax.set_ylim(0, 80)
    ax.set_yticks(range(0, 81, 20))
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=2.5, width=0.6)


def spread(positions, gap):
    """Move apart, about their midpoint, neighbouring ascending positions that are closer than gap."""
    positions = list(positions)
    for i in range(1, len(positions)):
        if positions[i] - positions[i - 1] < gap:
            middle = (positions[i - 1] + positions[i]) / 2
            positions[i - 1], positions[i] = middle - gap / 2, middle + gap / 2
    return positions


def load(path, metric):
    """Return {base condition: {window: score %}} and {window: share of the prompt middle truncation keeps}."""
    scores, share = {}, {}
    for row in read_csv(path):
        base = re.sub(r"_\d+k$", "", row["condition"])
        window = int(row["window"])
        scores.setdefault(base, {})[window] = 100 * float(row[metric])
        if base == "middle":
            share[window] = float(row["prompt kept"])
    return scores, share


def figure1():
    """Score against the share of the prompt that fits the budget, one panel per benchmark."""
    fig = Figure(figsize=(7.0, 2.5), layout="constrained")
    axes = fig.subplots(1, len(PANELS), sharey=True)
    for ax, (title, path, metric) in zip(axes, PANELS):
        scores, share = load(path, metric)
        if "full" in scores:
            full = scores["full"][262144]
            ax.axhline(full, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
            ax.plot(1.0, full, zorder=7, clip_on=False, **{**FULL_STYLE, "ls": "none"})
        for z, base in enumerate(STYLE, start=2):
            if base in scores:
                windows = sorted(scores[base])
                ax.plot([share[w] for w in windows], [scores[base][w] for w in windows], zorder=z, clip_on=False,
                        **line_style(base))
        budgets = ax.secondary_xaxis("top")
        # MRCR's 32K and 64K sit too close for their labels to clear each other, so the labels move slightly apart.
        budgets.set_xticks(spread([share[w] for w in sorted(share)], 0.14), [WINDOW_LABELS[w] for w in sorted(share)])
        budgets.tick_params(length=0, pad=1.5, labelcolor=INK)
        budgets.spines["top"].set_visible(False)
        ax.set_title(title, pad=3)
        ax.set_xlim(0, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        style_axes(ax)
    axes[0].set_ylabel("Score (%)")
    fig.supxlabel("Mean share of the prompt that fits the input budget; context window above each panel")

    bases = list(reversed(STYLE))
    handles = [Line2D([], [], **line_style(base)) for base in bases] + [Line2D([], [], **FULL_STYLE)]
    labels = [STYLE[base][0] for base in bases] + ["Full context (262K)"]
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels) // 2, frameon=False,
               handlelength=2.6, columnspacing=1.4)
    return fig


def figure2():
    """MRCR exact match by conversation length at the 262K window."""
    rows = {row["condition"]: row for row in read_csv(MRCR / "results.csv")}
    kept = defaultdict(list)
    for line in (MRCR / "direct/20261029_middle/predictions.jsonl").open():
        answer = json.loads(line)
        kept[answer["full_rendered_input_tokens"] // 10000].append(
            answer["final_rendered_input_tokens"] / answer["full_rendered_input_tokens"])
    shares = [sum(values) / len(values) for _, values in sorted(kept.items())]

    fig = Figure(figsize=(3.3, 2.15), layout="constrained")
    ax = fig.subplots()
    xs = range(len(CONVERSATIONS))
    bases = ["middle", "bm25", "upgraded", "oracle"]
    for z, base in enumerate(bases, start=2):
        ax.plot(xs, [100 * float(rows[base][f"exact match at {size}"]) for size in CONVERSATIONS], zorder=z,
                clip_on=False, **line_style(base))
    ax.set_xticks(xs, [f"{size}\n{share:.0%} fits" for size, share in zip(CONVERSATIONS, shares)])
    ax.set_xlim(-0.25, len(CONVERSATIONS) - 0.75)
    ax.set_xlabel("Conversation length at the 262K window")
    ax.set_ylabel("Exact match (%)")
    style_axes(ax)
    fig.legend([Line2D([], [], **line_style(base)) for base in reversed(bases)],
               [STYLE[base][0] for base in reversed(bases)], loc="outside upper center", ncol=2, frameon=False,
               handlelength=2.6, columnspacing=1.4)
    return fig


def kept_spans():
    """The documents of the example question, and the (document, start, end) characters each policy keeps at 64K."""
    from transformers import AutoTokenizer

    question = next(q for q in load_questions(REPO / DEFAULT_QUESTIONS_CSV) if q.case_id == EXAMPLE)
    documents = load_documents(question, REPO / DEFAULT_DOCUMENTS_ROOT)
    task = solver_task(EXAMPLE, question.document_set_id, documents, question.question)

    def run(mode, condition):
        folder = AA_LCR / mode / f"20261029_{condition}"
        record = next(row for row in map(json.loads, (folder / "execution.jsonl").open()) if row["case_id"] == EXAMPLE)
        return json.loads((folder / "manifest.json").read_text()), record

    spans = {condition: [(item["document_id"], item["char_start"], item["char_end"])
                         for item in run("hybrid", condition)[1]["selected_evidence_ranges"]]
             for condition in ("position", "upgraded")}
    # Middle truncation keeps a prefix and a suffix of the prompt: rebuild it and map both onto the documents.
    manifest, record = run("direct", "middle")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    request = truncate_prompt(tokenizer, task.render(None), manifest["max_input_tokens"], "middle")
    if chat_token_count(tokenizer, request) != record["final_rendered_input_tokens"]:
        raise ValueError("The rebuilt middle-truncated prompt differs from the run's")
    full, kept = task.render(None)[-1]["content"], request[-1]["content"]
    head = len(os.path.commonprefix([full, kept]))
    tail = min(len(os.path.commonprefix([full[::-1], kept[::-1]])), len(kept) - head)
    spans["middle"], cursor = [], 0
    for name, text in documents:
        start = full.index(text, cursor)
        cursor = start + len(text)
        for left, right in ((0, head), (len(full) - tail, len(full))):
            low, high = max(left - start, 0), min(right - start, len(text))
            if low < high:
                spans["middle"].append((name, low, high))
    return documents, spans


def figure3():
    """Which text of one AA-LCR prompt middle truncation, position and the recipe keep at the 64K window."""
    documents, spans = kept_spans()
    lengths = [len(text) for _, text in documents]
    gap = 0.015 * sum(lengths)
    starts = dict(zip((name for name, _ in documents), accumulate([0] + [length + gap for length in lengths[:-1]])))
    conditions = ["upgraded", "position", "middle"]

    fig = Figure(figsize=(3.3, 1.35), layout="constrained")
    ax = fig.subplots()
    for row, condition in enumerate(conditions):
        ax.broken_barh([(starts[name], length) for (name, _), length in zip(documents, lengths)], (row - 0.32, 0.64),
                       color=GRID, lw=0)
        ax.broken_barh([(starts[name] + low, high - low) for name, low, high in spans[condition]],
                       (row - 0.32, 0.64), color=STYLE[condition][1], lw=0)
    ax.set_yticks(range(len(conditions)), [STYLE[condition][0] for condition in conditions])
    ax.set_xticks([starts[name] + length / 2 for (name, _), length in zip(documents, lengths)],
                  [str(number) for number in range(1, len(documents) + 1)])
    ax.set_xlim(0, starts[documents[-1][0]] + lengths[-1])
    ax.set_xlabel("Documents of one question, to scale")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, labelcolor=INK)
    return fig


def figure4():
    """How selection builds a prompt: chunk the documents, rank and pack the chunks, render what is kept."""
    fig = Figure(figsize=(3.3, 1.6))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 3.3), ylim=(0, 1.6))
    ax.axis("off")
    kept, cell, height = STYLE["upgraded"][1], 0.22, 0.17

    def box(x, y, width, text, face, ink, edge="white"):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=face, edgecolor=edge, lw=0.7))
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", color=ink)
        return x + width

    def whole(x, y, text):
        # The instructions and the question, which every policy keeps whole.
        return box(x, y, 0.45 if text == "instr." else 0.55, text, "white", INK, edge=INK)

    def heading(y, text):
        ax.text(0.05, y, text, color=INK)

    heading(1.47, "1  Chunk each document")
    y = 1.16
    x = whole(0.05, y, "instr.") + 0.05
    for name, chunks in (("document 1", range(1, 6)), ("document 2", range(6, 10))):
        start = x
        for chunk in chunks:
            x = box(x, y, cell, str(chunk), GRID, INK)
        ax.text((start + x) / 2, y - 0.09, name, ha="center", va="center", color=MUTED)
        x += 0.05
    whole(x, y, "question")

    heading(0.87, "2  Rank, then pack in rank order up to the budget")
    y, x = 0.5, 0.55
    for rank, chunk in enumerate((7, 2, 8, 3, 1, 9, 4, 6, 5)):
        if rank == 5:
            ax.plot([x + 0.05] * 2, [y - 0.05, y + height + 0.05], color=INK, lw=0.8, ls=(0, (3, 2)))
            ax.text(x + 0.12, y + height + 0.08, "budget", ha="left", va="center", color=MUTED)
            x += 0.1
        x = box(x, y, cell, str(chunk), kept if rank < 5 else GRID, "white" if rank < 5 else MUTED)

    heading(0.31, "3  Render the kept text in its original order")
    y = 0.03
    x = whole(0.05, y, "instr.") + 0.05
    # None separates the documents; "[…]" is the omission marker left where text was dropped.
    for item in ("1", "2", "3", "[…]", None, "[…]", "7", "8", "[…]"):
        if item is None:
            x += 0.05
        elif item == "[…]":
            x = box(x, y, 0.24, item, "white", MUTED, edge=AXIS)
        else:
            x = box(x, y, cell, item, kept, "white")
    whole(x + 0.05, y, "question")
    return fig


# Each model's suites with thinking off and on, its colour and its marker; thinking on fills the marker.
CONFIGURATIONS = [("Qwen3.6", ("20261029", "20261130_think"), "#2a78d6", "o"),
                  ("DeepSeek", ("20261130_dsv4", "20261130_dsv4_think"), "#c2185b", "s")]
# The windows all four configurations run, with each window's condition suffix.
LEAD_PANELS = [
    ("AA-LCR", "aa_lcr/suites/{}/intervals-gpt-5.6-luna.csv", {32768: "_32k", 65536: "", 81920: "_80k"}),
    ("MRCR v2", "mrcr_v2/suites/{}/intervals.csv", {32768: "_32k", 65536: "_64k", 131072: "_128k"}),
    ("LongBench-v2", "longbench_v2/suites/{}/intervals.csv", {32768: "_32k", 65536: "", 131072: "_128k"}),
]


def configuration_style(color, marker, thinking):
    return dict(color=color, ls="none", marker=marker, ms=3.6, mfc=color if thinking else "white", mec=color,
                mew=0.8)


def middle_loss(rows, panel, suffix):
    """Points that middle truncation loses at a window: against full context, or on MRCR against the oracle at
    that window, which only Qwen3.6 without thinking runs at 32K."""
    if panel == "MRCR v2":
        row = rows.get((f"oracle{suffix}", f"middle{suffix}"))
        return None if row is None else 100 * float(row["difference"])
    return -100 * float(rows[(f"middle{suffix}", "full")]["difference"])


def figure5():
    """The recipe's lead over middle truncation at each window, over what middle truncation loses there, for both
    models with thinking off and on."""
    fig = Figure(figsize=(3.3, 2.1), layout="constrained")
    axes = fig.subplots(1, len(LEAD_PANELS), sharey=True)
    series = [(suite, color, marker, thinking) for _, suites, color, marker in CONFIGURATIONS
              for thinking, suite in enumerate(suites)]
    for ax, (title, path, suffixes) in zip(axes, LEAD_PANELS):
        ax.axhline(0, color=INK, lw=0.6, zorder=1)
        for index, (suite, color, marker, thinking) in enumerate(series):
            rows = {(row["condition"], row["baseline"]): row for row in read_csv(SUITES / path.format(suite))}
            for slot, suffix in enumerate(suffixes.values()):
                x = slot + (index - 1.5) * 0.2
                loss = middle_loss(rows, title, suffix)
                if loss is not None:
                    ax.bar(x, loss, width=0.15, color=color, alpha=0.22, lw=0, zorder=2)
                row = rows[(f"upgraded{suffix}", f"middle{suffix}")]
                difference, low, high = (100 * float(row[key]) for key in ("difference", "95% low", "95% high"))
                ax.errorbar(x, difference, yerr=[[difference - low], [high - difference]],
                            elinewidth=0.7, capsize=0, zorder=3, clip_on=False,
                            **configuration_style(color, marker, thinking))
        ax.set_xticks(range(len(suffixes)), [WINDOW_LABELS[window] for window in suffixes])
        ax.set_xlim(-0.5, len(suffixes) - 0.5)
        ax.set_title(title, pad=3)
        ax.set_ylim(-10, 80)
        ax.set_yticks(range(0, 81, 20))
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK, length=2.5, width=0.6)
    axes[0].set_ylabel("Points above middle truncation")
    handles = [Line2D([], [], **configuration_style(color, marker, thinking))
               for _, _, color, marker in CONFIGURATIONS for thinking in (0, 1)]
    labels = [f"{model}, thinking {state}" for model, *_ in CONFIGURATIONS for state in ("off", "on")]
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False,
               handletextpad=0.3, columnspacing=1.2)
    return fig


def save(figure, name):
    """Write a figure with its text as outlines, since AAAI rejects the CID (Identity-H) fonts that matplotlib
    embeds; the Omit flags keep the file the same from run to run."""
    with tempfile.TemporaryDirectory() as folder:
        drawn = Path(folder) / name
        figure.savefig(drawn, metadata={"CreationDate": None})
        subprocess.run(["gs", "-q", "-o", str(HERE / name), "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                        "-dOmitInfoDate", "-dOmitID", "-dOmitXMP", str(drawn)], check=True)


if __name__ == "__main__":
    import matplotlib

    matplotlib.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        # AAAI's smallest allowed size for text in a figure; every text element takes it.
        "font.size": 9,
        "axes.titlesize": 9,
        "figure.labelsize": 9,
        "pdf.fonttype": 42,
    })
    save(figure1(), "figure1.pdf")
    save(figure2(), "figure2.pdf")
    save(figure3(), "figure3.pdf")
    save(figure4(), "figure4.pdf")
    save(figure5(), "figure5.pdf")
