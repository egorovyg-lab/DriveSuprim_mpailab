#!/usr/bin/env python3
"""Strict, stdlib-only validation of a full historical NAVSIM v2 result CSV."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import re
import sys

SCENES = 12146
HISTORICAL = 83.0676746838
DEFAULT_TOKENS = (
    Path(__file__).resolve().parents[3]
    / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
)


def load_tokens(path):
    """Only accept the repository's bounded tokens YAML list or one token/line."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        sections = text.split("\ntokens:")
        if len(sections) != 2 or sections[1].splitlines()[0].strip():
            raise ValueError("Expected exactly one top-level 'tokens:' block list")
        tokens = []
        for line in sections[1].splitlines()[1:]:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = re.fullmatch(r"""  - ['"]([0-9a-f]{16})['"]\s*""", line)
            if not match:
                raise ValueError(f"Unsupported tokens YAML line: {line!r}")
            tokens.append(match[1])
    else:
        tokens = [line.strip() for line in text.splitlines() if line.strip()]
    if len(tokens) != SCENES or len(set(tokens)) != SCENES:
        raise ValueError(f"Expected {SCENES} unique reference tokens, got {len(tokens)} rows / {len(set(tokens))} unique")
    if any(not re.fullmatch("[0-9a-f]{16}", token) for token in tokens):
        raise ValueError("Reference tokens must be 16 lowercase hex characters")
    return set(tokens)


def unit_score(row):
    value = float(row["score"])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Non-finite/out-of-range score for {row['token']}: {row['score']}")
    return value


def summarize(csv_path, tokens_path):
    expected = load_tokens(tokens_path)
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"token", "valid", "score"} <= set(reader.fieldnames or []):
            raise ValueError("CSV requires token, valid, score columns")
        rows = list(reader)
    summaries = [row for row in rows if row["token"] == "average_all_frames"]
    scenes = [row for row in rows if row["token"] != "average_all_frames"]
    counts = Counter(row["token"] for row in scenes)
    missing = expected - counts.keys()
    extra = counts.keys() - expected
    duplicates = [token for token, count in counts.items() if count > 1]
    failed = [row["token"] for row in scenes if row["valid"].strip().lower() != "true"]
    print(f"scenes={len(scenes)} unique={len(counts)} expected={SCENES} "
          f"missing={len(missing)} unexpected={len(extra)} duplicates={len(duplicates)} failed={len(failed)} "
          f"summary_rows={len(summaries)}")
    errors = []
    for label, values in (("missing", missing), ("unexpected", extra), ("duplicate", duplicates), ("failed", failed)):
        if values:
            errors.append(f"{label} tokens (first 5): {sorted(values)[:5]}")
    if len(scenes) != SCENES or len(summaries) != 1:
        errors.append("Require exactly 12146 scene rows and one average_all_frames row")
    if errors:
        raise ValueError("; ".join(errors))
    scores = [unit_score(row) for row in scenes]
    summary = summaries[0]
    if summary["valid"].strip().lower() != "true":
        raise ValueError("average_all_frames.valid is not true")
    raw_mean = math.fsum(scores) / len(scores)
    reported = unit_score(summary)
    difference = raw_mean - reported
    print(f"raw_scene_mean={raw_mean:.15g} raw_summary={reported:.15g} raw_delta={difference:.3g}")
    print(f"EPDMS_0_100={raw_mean * 100:.10f} historical={HISTORICAL:.10f} "
          f"delta_points={raw_mean * 100 - HISTORICAL:+.10f}")
    if not math.isclose(raw_mean, reported, rel_tol=0, abs_tol=1e-10):
        raise ValueError("average_all_frames.score disagrees with scene mean (tolerance 1e-10 raw)")
    print("PASS: complete valid scene set and consistent aggregate; numerical proximity is NOT reproduction equivalence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--tokens", type=Path, default=DEFAULT_TOKENS,
                        help="Reference navtest YAML or one-token-per-line file (12146 unique tokens)")
    args = parser.parse_args()
    try:
        summarize(args.csv, args.tokens)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
