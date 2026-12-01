"""Prove the acceptance oracle rejects deliberately reversed set subtraction."""

import io
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import test_vocabulary_drift as checks

source = Path(__file__).with_name("vocabulary_drift.py").read_text(encoding="utf-8")
needle = '"added": sorted(new - old)'
assert source.count(needle) == 1
mutant = types.ModuleType("mutated_drift")
exec(compile(source.replace(needle, '"added": sorted(old - new)'),
             "<reversed-subtraction-mutant>", "exec"), mutant.__dict__)
with patch.object(checks, "drift", mutant):
    result = unittest.TextTestRunner(stream=io.StringIO()).run(
        checks.DriftTests("test_exact_report"))
if len(result.failures) != 1 or result.errors:
    raise SystemExit("FAIL: reversed subtraction was not rejected by an assertion")
print("PASS: reversed subtraction rejected by test_exact_report (1 assertion failure)")
