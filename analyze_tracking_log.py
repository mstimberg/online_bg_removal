#!/usr/bin/env python3
"""Summarize "Start:"/"End:" profiling pairs from a tracking log.

The tracking pipeline (image_processing/tracker.py and
image_processing/regionprops.py) writes debug messages of the form

    {created}s\t{threadName}\t{levelname}\t{funcName}:{lineno}\t{index}\t"{message}"

with messages such as "Start: Determining labels" / "End: Determining labels".
This script parses such a log, matches each Start/End pair, and reports for
every operation:

  * the total number of occurrences,
  * the mean duration (End timestamp - Start timestamp),
  * the standard deviation of the duration.

Operations that carry a frame index in the log's index column are summarized
per frame; operations without one (index -1, e.g. track linking) are
summarized as global/one-off operations.

Usage:
    python analyze_tracking_log.py tracking.log
    python analyze_tracking_log.py tracking.log --csv summary.csv
    python analyze_tracking_log.py tracking.log --per-frame
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict, deque

LINE_RE = re.compile(
    r"^(?P<created>\d+\.\d+)s?\t"
    r"(?P<thread>\S+)\t"
    r"(?P<level>\w+)\t"
    r"(?P<location>\S+)\t"
    r"(?P<index>-?\d+)\t"
    r'"(?P<message>.*)"$'
)

# Normalization rules applied to the message text to obtain a stable
# operation name. Variable parts (frame numbers, file paths, ...) are
# replaced by placeholders (or dropped) so that "Start: X" and "End: X"
# match even when the two messages carry different details, e.g. the start
# message includes the file name while the end message does not.
_NORMALIZATIONS = (
    (re.compile(r" from '[^']*'"), ""),  # file paths
    (re.compile(r" for frame \d+"), " for frame {N}"),
    (re.compile(r" in frame \d+"), " in frame {N}"),
    (re.compile(r" for epoch -?\d+"), " for epoch {N}"),
    (re.compile(r" over \d+ segments"), ""),  # "Calculating features over N segments"
    (re.compile(r" \(\d+\.?\d*\)$"), ""),  # "Computing Otsu threshold (0.5)"
    (re.compile(r"^Tracking frame \d+"), "Tracking frame {N}"),
    (re.compile(r"Reading file '[^']*'"), "Reading file"),
    (re.compile(r"Writing frame -?\d+ to '[^']*'"), "Writing frame {N}"),
    # Start/End text mismatch in background_remover.pyw: the start message
    # carries details ("for N frames, up to M") that the end message lacks.
    (re.compile(r"Removing background for \d+ frames, up to -?\d+"), "Removing background"),
    (re.compile(r"Calculating background for \d+ frames up to -?\d+"), "Calculating background"),
)


def normalize_message(message: str) -> str:
    for pattern, replacement in _NORMALIZATIONS:
        message = pattern.sub(replacement, message)
    return message


def parse_log(path: str):
    """Yield (created, index, message) tuples for every parseable log line."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            match = LINE_RE.match(line.rstrip("\n"))
            if not match:
                continue
            yield (
                float(match.group("created")),
                int(match.group("index")),
                match.group("message"),
            )


def analyze(path: str):
    """Match Start/End pairs and return per-operation duration lists.

    Start/End messages are paired per (operation_name, index) so that
    interleaved frames are matched correctly; the returned durations are
    then aggregated per operation name.

    Returns (durations, unmatched_starts, unmatched_ends) where durations
    maps (operation_name, index) to a list of durations in seconds, and the
    unmatched lists contain (created, index, message) tuples.
    """
    starts: dict[tuple[str, int], deque[tuple[float, int, str]]] = defaultdict(deque)
    durations: dict[tuple[str, int], list[float]] = defaultdict(list)
    unmatched_starts: list[tuple[float, int, str]] = []
    unmatched_ends: list[tuple[float, int, str]] = []

    for created, index, message in parse_log(path):
        if message.startswith("Start: "):
            name = normalize_message(message[len("Start: "):])
            starts[(name, index)].append((created, index, message))
        elif message.startswith("End: "):
            name = normalize_message(message[len("End: "):])
            key = (name, index)
            queue = starts.get(key)
            if queue:
                start, _, _ = queue.popleft()
                durations[key].append(created - start)
            else:
                unmatched_ends.append((created, index, message))
        # non-profiling messages are ignored

    for queue in starts.values():
        unmatched_starts.extend(queue)

    return durations, unmatched_starts, unmatched_ends


def build_rows(durations, min_occurrences):
    """Aggregate per-(name, index) durations into one row per operation."""
    by_name: dict[str, list[float]] = defaultdict(list)
    per_frame: set[str] = set()
    for (name, index), values in durations.items():
        by_name[name].extend(values)
        if index >= 0:
            per_frame.add(name)

    rows = []
    for name, values in by_name.items():
        if len(values) < min_occurrences:
            continue
        rows.append(
            {
                "operation": name,
                "type": "per-frame" if name in per_frame else "global",
                "occurrences": len(values),
                "mean": statistics.mean(values),
                "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "total": sum(values),
            }
        )
    rows.sort(key=lambda r: r["mean"], reverse=True)
    return rows


def print_table(rows, out=None):
    out = out or sys.stdout
    headers = ("Operation", "Type", "Occurrences", "Mean (s)", "Std dev (s)", "Total (s)")
    data = [
        (
            r["operation"],
            r["type"],
            str(r["occurrences"]),
            f"{r['mean']:.6f}",
            f"{r['stddev']:.6f}",
            f"{r['total']:.6f}",
        )
        for r in rows
    ]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in data))
        for i in range(len(headers))
    ]
    fmt = "  ".join(
        (
            f"{{:<{widths[0]}}}",
            f"{{:<{widths[1]}}}",
            f"{{:>{widths[2]}}}",
            f"{{:>{widths[3]}}}",
            f"{{:>{widths[4]}}}",
            f"{{:>{widths[5]}}}",
        )
    )
    out.write(fmt.format(*headers) + "\n")
    out.write("  ".join("-" * w for w in widths) + "\n")
    for row in data:
        out.write(fmt.format(*row) + "\n")


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["operation", "type", "occurrences", "mean", "stddev", "total"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_per_frame(durations, out=None):
    out = out or sys.stdout
    names = sorted({name for (name, index) in durations if index >= 0})
    if not names:
        return
    out.write("\nPer-frame durations (seconds):\n")
    for name in names:
        out.write(f"  {name}:\n")
        frames = sorted(
            (index, statistics.mean(values))
            for (n, index), values in durations.items()
            if n == name and index >= 0
        )
        for index, duration in frames:
            out.write(f"    frame {index}: {duration:.6f}\n")

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarize Start/End profiling pairs from a tracking log."
    )
    parser.add_argument("logfile", help="Path to the tracking log file")
    parser.add_argument(
        "--csv",
        metavar="FILE",
        help="Write the summary table to FILE as CSV",
    )
    parser.add_argument(
        "--per-frame",
        action="store_true",
        help="Also print per-frame durations for per-frame operations",
    )
    parser.add_argument(
        "--min-occurrences",
        type=int,
        default=1,
        metavar="N",
        help="Only report operations with at least N occurrences (default: 1)",
    )
    args = parser.parse_args(argv)

    durations, unmatched_starts, unmatched_ends = analyze(args.logfile)

    if not durations:
        print(f"No Start/End pairs found in '{args.logfile}'.", file=sys.stderr)
        return 1

    rows = build_rows(durations, args.min_occurrences)
    print_table(rows)
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nSummary written to '{args.csv}'.", file=sys.stderr)
    if args.per_frame:
        print_per_frame(durations)

    if unmatched_starts or unmatched_ends:
        print(
            f"Warning: {len(unmatched_starts)} unmatched Start and "
            f"{len(unmatched_ends)} unmatched End message(s).",
            file=sys.stderr,
        )
        for created, index, message in unmatched_starts:
            print(f"  unmatched Start ({index}): {message}", file=sys.stderr)
        for created, index, message in unmatched_ends:
            print(f"  unmatched End ({index}): {message}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
