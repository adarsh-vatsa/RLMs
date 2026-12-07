"""Rebuild MRCR suites' evidence-recall tables from their runs and compare them with the stored ones.

The rebuilt middle-truncated prompts need the tokenizer of the model that ran each suite, so run this where that
tokenizer is cached or can be downloaded. On Jarvis, from the repository root:
  CLIENT_CMD="uv run python -u aaai-2027/checks/mrcr_visibility.py" bash jarvis/run.sh submit client
By default it checks DeepSeek's two suites. Nothing is written; the exit code is 1 if anything differs.
"""

import argparse
import contextlib
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import mrcr_v2.visibility as visibility  # noqa: E402
from execution.tokens import chat_token_count, load_tokenizer  # noqa: E402
from mrcr_v2.dataset import REVISIONS, file_hash, load_prepared, tokenizer_metadata  # noqa: E402

SUITES = REPO / "benchmark_artifacts/mrcr_v2/suites"


def dataset_dir(manifests):
    """The prepared dataset whose manifest the suite's runs recorded."""
    wanted = {manifest["dataset_manifest_sha256"] for manifest in manifests}
    found = [path.parent for path in (REPO / "benchmark_data").glob("mrcr_v2*/dataset_manifest.json")
             if file_hash(path) in wanted]
    if len(wanted) != 1 or len(found) != 1:
        raise ValueError(f"Expected one prepared dataset for the suite, found {[str(path) for path in found]}")
    return found[0]


def differences(rows, stored, key, columns):
    """Cells that differ from the stored CSV, which rounds floats to 4 decimals."""
    stored = {key(row): row for row in csv.DictReader(stored.open(newline=""))}
    found = []
    for row in rows:
        old = stored.pop(key(row), None)
        if old is None:
            found.append(f"{key(row)}: not in the stored table")
            continue
        for column in columns:
            new = row.get(column, "")
            same = (str(new) == old[column] if new == "" or old[column] == "" or isinstance(new, str)
                    else abs(round(float(new), 4) - float(old[column])) < 1e-9)
            if not same:
                found.append(f"{key(row)} {column}: rebuilt {new}, stored {old[column]}")
    return found + [f"{name}: stored but not rebuilt" for name in stored]


def percent(value):
    return "-" if value == "" else f"{100 * value:.1f}"


def check(suite, tokenizers):
    runs = [path.parent for mode in ("direct", "hybrid") for path in (suite / mode).glob("*/manifest.json")]
    manifests = [json.loads((run / "manifest.json").read_text()) for run in runs]
    data = dataset_dir(manifests)
    dataset, _ = load_prepared(data)
    (model,) = {manifest["executor_model"] for manifest in manifests}
    if model not in tokenizers:
        tokenizers[model] = load_tokenizer(model, REVISIONS.get(model))
    tokenizer = tokenizers[model]
    metadata = tokenizer_metadata(tokenizer, model)
    changed = sorted(key for key in metadata if metadata[key] != dataset["tokenizer"].get(key))

    # Every rebuilt prompt must have the token count its run recorded, which shows that this tokenizer builds the
    # run's prompts. That is a stronger test than the tokenizer metadata, which also changes with the transformers
    # version, so the metadata is reported rather than enforced.
    counts = {"same": 0, "different": []}
    rebuilt = {}
    truncate, visible = visibility.truncate_prompt, visibility.visible

    def truncate_and_keep(tokenizer, messages, *args, **kwargs):
        rebuilt["messages"] = truncate(tokenizer, messages, *args, **kwargs)
        return rebuilt["messages"]

    def visible_and_count(record, manifest, *args, **kwargs):
        rebuilt.clear()
        shown = visible(record, manifest, *args, **kwargs)
        if rebuilt:
            tokens = chat_token_count(tokenizer, rebuilt["messages"])
            if tokens == record["final_rendered_input_tokens"]:
                counts["same"] += 1
            else:
                counts["different"].append(f"{manifest['run_id']} {record['case_id'][:12]}: rebuilt {tokens} tokens, "
                                           f"run {record['final_rendered_input_tokens']}")
        return shown

    visibility.truncate_prompt, visibility.visible = truncate_and_keep, visible_and_count
    visibility.tokenizer_metadata = lambda tokenizer, model: dataset["tokenizer"]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            columns, rows, needle_columns, needle_rows = visibility.summarize(
                suite, data, tokenizer_factory=lambda model, revision: tokenizer)
    finally:
        visibility.truncate_prompt, visibility.visible = truncate, visible
        visibility.tokenizer_metadata = tokenizer_metadata

    problems = (differences(rows, suite / "visibility.csv", lambda row: row["condition"],
                            [column for column in columns if column != "policy"])
                + differences(needle_rows, suite / "visibility-needles.csv",
                              lambda row: (row["condition"], str(row["needle turns visible"])),
                              ["questions", "exact matches", "oracle exact matches"])
                + counts["different"])
    print(f"\n== {suite.name}: {model}, dataset {data.name}")
    print(f"Tokenizer metadata: {'as recorded' if not changed else 'differs in ' + ', '.join(changed)}")
    print(f"Rebuilt truncated prompts with the run's token count: {counts['same']} of "
          f"{counts['same'] + len(counts['different'])}")
    print(f"Rows rebuilt: {len(rows)} visibility, {len(needle_rows)} needle; differences from the stored tables: "
          f"{len(problems)}")
    for problem in problems:
        print(f"  {problem}")
    print("condition, window, target recall %, all needles %, EM given target % (n), EM given target missing %, EM %")
    for row in sorted(rows, key=lambda row: (row["condition"].split("_")[0], row["window"])):
        target = round(row["target visible"] * row["questions"])
        print(f"  {row['condition']}, {row['window']}, {percent(row['target visible'])}, "
              f"{percent(row['all needles visible'])}, {percent(row['exact match given target visible'])} ({target}), "
              f"{percent(row['exact match given target hidden'])}, {percent(row['exact match'])}")
    return not problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suites", nargs="*", default=["20261130_dsv4", "20261130_dsv4_think"],
                        help="Suite IDs under benchmark_artifacts/mrcr_v2/suites")
    args = parser.parse_args(argv)
    tokenizers = {}
    passed = [check(SUITES / suite, tokenizers) for suite in args.suites]
    print(f"\n{'All suites match.' if all(passed) else 'Some suites differ; see above.'}")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
