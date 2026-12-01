"""Bounded offline acceptance checks against the actual installed package."""

import contextlib
import io
import json
import socket
import unittest
from unittest.mock import patch

import sklearn
import vocabulary_drift as drift

BEFORE = ["red apple", "blue berry"]
AFTER = ["red apple", "green pear"]
EXPECTED = {"added": ["green", "pear"], "removed": ["berry", "blue"],
            "shared": ["apple", "red"], "status": "ok"}
ERROR = {"status": "error", "error": "empty_vocabulary"}


class DriftTests(unittest.TestCase):
    def setUp(self):
        guard = patch.object(socket.socket, "connect",
                             side_effect=AssertionError("network forbidden"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_real_pinned_package(self):
        self.assertEqual(sklearn.__version__, "1.9.1")
        self.assertTrue(drift.CountVectorizer.__module__.startswith("sklearn."))
        vectorizer = drift.CountVectorizer(binary=True)
        self.assertEqual(vectorizer.fit_transform(["red red apple"]).toarray().tolist(),
                         [[1, 1]])
        self.assertEqual(vectorizer.get_feature_names_out().tolist(), ["apple", "red"])

    def test_exact_report(self):
        self.assertEqual(drift.compare_batches(BEFORE, AFTER), EXPECTED)

    def test_identical(self):
        self.assertEqual(drift.compare_batches(BEFORE, BEFORE),
                         {"added": [], "removed": [],
                          "shared": ["apple", "berry", "blue", "red"], "status": "ok"})

    def test_swap(self):
        result = drift.compare_batches(AFTER, BEFORE)
        self.assertEqual(result, {**EXPECTED, "added": EXPECTED["removed"],
                                  "removed": EXPECTED["added"]})

    def test_errors_both_positions_without_partial_report(self):
        for bad in ([], ["", "  "], ["a", "b c"], ["!!!"]):
            for before, after in ((bad, AFTER), (BEFORE, bad)):
                with self.subTest(before=before, after=after):
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        status = drift.main(["--before", json.dumps(before),
                                             "--after", json.dumps(after)])
                    self.assertEqual(status, 1)
                    self.assertEqual(json.loads(output.getvalue()), ERROR)
                    self.assertEqual(len(output.getvalue().splitlines()), 1)

    def test_cli_default(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(drift.main([]), 0)
        self.assertEqual(json.loads(output.getvalue()), EXPECTED)

    def test_order_frequency_and_case(self):
        self.assertEqual(drift.compare_batches(["BLUE berry", "red red apple"],
                                              ["green pear", "RED apple"]), EXPECTED)

    def test_invalid_input(self):
        for bad in (None, "red apple", [1], {}):
            self.assertEqual(drift.compare_batches(bad, AFTER),
                             {"status": "error", "error": "invalid_batch"})
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(drift.main(["--before", "["]), 1)
        self.assertEqual(json.loads(output.getvalue()),
                         {"status": "error", "error": "invalid_json"})


if __name__ == "__main__":
    unittest.main()
