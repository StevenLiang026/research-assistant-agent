"""The README number check of the public copy: every result number the READMEs quote is the report's.

    python scripts/check_public_numbers.py [--readme README.md ...] [--numbers results/numbers.json] \\
        [--provenance docs/provenance.md]

The public repository is an export of a private one (docs/provenance.md). It holds the report,
results/numbers.json, and the aggregate result files; the per-item results, the results of the test-set
openings and the test sets' access logs stay in the private repository. So this is the private check
(scripts/check_readme_numbers.py, research_agent.eval.numbers) without what is not here. It reads both
READMEs, the English front page README.md and the Chinese full text README.zh-CN.md (READMES), unless
--readme (repeatable) names the ones to read; each must exist, and in each:

- every marker block <!-- num:KEY -->VALUE<!-- /num --> outside code is well formed, and VALUE is the report's
  numbers[KEY], compared as strings (research_agent.eval.numbers.markers and unclosed);
- the counts of test-set openings, test_set.opens and test_set_v2.opens, which the private check counts in the
  access logs, must equal the counts docs/provenance.md records in the same marker form, and every count it
  records must be stated.

Every source of the report that is here still has the SHA-256 the report recorded; a source that is not here
is one the export leaves out, and is counted, not failed (the export checks, when it builds this copy, that
every absent source is one its rules leave out).

Prints one line per problem, then a summary line; exit 1 when there is a problem, 0 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from research_agent.eval.lock import sha256_of
from research_agent.eval.numbers import TEST_SET_OPENS, TEST_SET_V2_OPENS, markers, unclosed

README = Path("README.md")
READMES = (README, Path("README.zh-CN.md"))  # the English front page and the Chinese full text
NUMBERS = Path("results/numbers.json")
PROVENANCE = Path("docs/provenance.md")
OPENS = (TEST_SET_OPENS, TEST_SET_V2_OPENS)


def check(readmes: tuple[Path, ...] = READMES, numbers: Path = NUMBERS, provenance: Path = PROVENANCE,
          root: Path = Path(".")) -> tuple[list[str], dict[str, int]]:
    """(problems, counts): one line per problem, and how many markers, opens, present and absent sources."""
    root, numbers, provenance = Path(root), Path(numbers), Path(provenance)
    problems: list[str] = []
    counts = {"markers": 0, "opens": 0, "sources_present": 0, "sources_absent": 0}

    recorded: dict[str, str] = {}
    if (root / provenance).exists():
        recorded = {key: value for key, value, _ in markers((root / provenance).read_text(encoding="utf-8"))
                    if key in OPENS}
    report_path = root / numbers
    report, not_json = None, None
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            not_json = f"{numbers.as_posix()}: not valid JSON ({exc})"
    values = (report or {}).get("numbers", {})

    for readme in map(Path, readmes):
        shown = readme.as_posix()
        if not (root / readme).is_file():
            problems.append(f"{shown}: no such file")
            continue
        text = (root / readme).read_text(encoding="utf-8")
        found = markers(text)
        problems += [f"{shown}:{line}: malformed marker block" for line in unclosed(text)]
        for key, value, line in found:
            if key not in OPENS:
                continue
            counts["opens"] += 1
            if key not in recorded:
                problems.append(f"{shown}:{line}: {key} is not recorded in {provenance.as_posix()}")
            elif value != recorded[key]:
                problems.append(f"{shown}:{line}: {key} is {value!r}, {provenance.as_posix()} "
                                f"records {recorded[key]!r}")
        stated = {key for key, _, _ in found}
        problems += [f"{shown}: {provenance.as_posix()} records {key} as {recorded[key]!r}; state it as "
                     f"<!-- num:{key} -->{recorded[key]}<!-- /num -->" for key in OPENS
                     if key in recorded and key not in stated]

        quoted = [(key, value, line) for key, value, line in found if key not in OPENS]
        if quoted and not report_path.exists():
            problems.append(f"{shown}: {len(quoted)} marker(s) but no report at {numbers.as_posix()}")
        if report is None:
            continue
        for key, value, line in quoted:
            counts["markers"] += 1
            if key not in values:
                problems.append(f"{shown}:{line}: {key} is not in {numbers.as_posix()}")
            elif value != values[key]:
                problems.append(f"{shown}:{line}: {key} is {value!r}, the report says {values[key]!r}")

    if not_json:
        problems.append(not_json)
    for source, digest in (report or {}).get("sources", {}).items():
        path = root / source
        if not path.exists():
            counts["sources_absent"] += 1
            continue
        counts["sources_present"] += 1
        if sha256_of(path) != digest:
            problems.append(f"{numbers.as_posix()}: source {source} changed since the report was built")
    return problems, counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the READMEs' result numbers against the report.")
    ap.add_argument("--readme", type=Path, action="append",
                    help="a README to check; repeatable (default: README.md and README.zh-CN.md)")
    ap.add_argument("--numbers", type=Path, default=NUMBERS)
    ap.add_argument("--provenance", type=Path, default=PROVENANCE)
    args = ap.parse_args(argv)
    readmes = tuple(args.readme or READMES)
    problems, counts = check(readmes, args.numbers, args.provenance)
    for problem in problems:
        print(problem)
    print(f"{counts['markers']} number(s) and {counts['opens']} opening count(s) checked in {len(readmes)} "
          f"README(s); {counts['sources_present']} source(s) of the report here, hash-checked; "
          f"{counts['sources_absent']} kept in the private repository; {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
