"""Run the MatchMind test suite.

Uses pytest if available; otherwise falls back to a minimal runner that imports
each tests/test_*.py module and calls every top-level ``test_*`` function. This
means the suite works even on a machine where pytest can't be installed.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore", message=".*numexpr.*")
warnings.filterwarnings("ignore", message=".*bottleneck.*")

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TESTS = os.path.join(ROOT, "tests")


def _with_pytest() -> int | None:
    try:
        import pytest
    except ImportError:
        return None
    return pytest.main(["-q", TESTS])


def _plain() -> int:
    files = sorted(f for f in os.listdir(TESTS)
                   if f.startswith("test_") and f.endswith(".py"))
    passed = failed = 0
    failures = []
    for fname in files:
        path = os.path.join(TESTS, fname)
        spec = importlib.util.spec_from_file_location(fname[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in dir(mod):
            if name.startswith("test_") and callable(getattr(mod, name)):
                try:
                    getattr(mod, name)()
                    passed += 1
                except Exception:
                    failed += 1
                    failures.append(f"{fname}::{name}\n{traceback.format_exc()}")
    print(f"\n{passed} passed, {failed} failed")
    for f in failures:
        print("-" * 60)
        print(f)
    return 1 if failed else 0


if __name__ == "__main__":
    code = _with_pytest()
    if code is None:
        print("pytest not found -- using built-in runner")
        code = _plain()
    sys.exit(int(code))
