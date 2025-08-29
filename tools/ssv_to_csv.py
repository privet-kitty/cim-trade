#!/usr/bin/env python3
"""
Convert semicolon-separated value (SSV) stream to comma-separated value (CSV) format.
Each field will be enclosed in double quotes and any existing double quotes will be escaped.
Empty lines are skipped.
"""

import csv
import sys
from typing import TextIO


def ssv_to_csv(
    input_stream: TextIO | None = None, output_stream: TextIO | None = None, skip_lines: int = 0
) -> None:
    """
    Convert semicolon-separated stream to CSV format and print to output stream.
    Empty lines are skipped during conversion.

    Args:
        input_stream: Input stream to read from (defaults to sys.stdin)
        output_stream: Output stream to write to (defaults to sys.stdout)
        skip_lines: Number of lines to skip from the beginning (defaults to 0)
    """
    if input_stream is None:
        input_stream = sys.stdin
    if output_stream is None:
        output_stream = sys.stdout

    # Skip specified number of lines
    for _ in range(skip_lines):
        try:
            next(input_stream)
        except StopIteration:
            break

    reader = csv.reader(input_stream, delimiter=";")
    writer = csv.writer(output_stream, quoting=csv.QUOTE_ALL)
    for row in reader:
        # Skip empty lines
        if not row or all(field.strip() == "" for field in row):
            continue
        writer.writerow(row)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert semicolon-separated value (SSV) stream to CSV format"
    )
    parser.add_argument("input_file", nargs="?", help="Input SSV file (defaults to stdin)")
    parser.add_argument(
        "--skip",
        "-s",
        type=int,
        default=0,
        help="Number of lines to skip from the beginning (default: 0)",
    )

    args = parser.parse_args()

    if args.input_file:
        with open(args.input_file, "r", encoding="latin-1") as infile:
            ssv_to_csv(infile, skip_lines=args.skip)
    else:
        ssv_to_csv(skip_lines=args.skip)
