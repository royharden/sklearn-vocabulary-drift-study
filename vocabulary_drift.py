"""Compare vocabularies from two synthetic text batches with scikit-learn."""

import argparse
import json
from collections.abc import Sequence

from sklearn.feature_extraction.text import CountVectorizer


def vocabulary(batch: Sequence[str]) -> set[str]:
    """Fit a fresh binary vectorizer using the default tokenizer."""
    vectorizer = CountVectorizer(binary=True)
    vectorizer.fit_transform(batch)
    return set(vectorizer.get_feature_names_out())


def compare_batches(before: list[str], after: list[str]) -> dict:
    """Return a complete sorted report, or a single controlled error."""
    if any(not isinstance(batch, list) or
           any(not isinstance(text, str) for text in batch)
           for batch in (before, after)):
        return {"status": "error", "error": "invalid_batch"}
    try:
        old = vocabulary(before)
        new = vocabulary(after)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return {"status": "error", "error": "empty_vocabulary"}
    return {
        "added": sorted(new - old),
        "removed": sorted(old - new),
        "shared": sorted(old & new),
        "status": "ok",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", default='["red apple", "blue berry"]',
                        help="JSON array of synthetic documents")
    parser.add_argument("--after", default='["red apple", "green pear"]',
                        help="JSON array of synthetic documents")
    args = parser.parse_args(argv)
    try:
        before, after = json.loads(args.before), json.loads(args.after)
    except json.JSONDecodeError:
        report = {"status": "error", "error": "invalid_json"}
    else:
        report = compare_batches(before, after)
    print(json.dumps(report, separators=(",", ":")))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
