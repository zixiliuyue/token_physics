"""TokenPhysics 全仓统一单元测试与编译校验入口。

用法：
  python3 run_all_tests.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    test_dirs = [
        root / "tests",
        *[p / "tests" for p in sorted(root.glob("p[0-9][0-9]_*")) if (p / "tests").is_dir()],
    ]
    for td in test_dirs:
        suite.addTests(loader.discover(start_dir=str(td), pattern="test_*.py", top_level_dir=str(td)))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
