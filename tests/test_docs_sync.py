"""文档体系完整性与防漂移校验单元测试。"""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.generate_portal import GUIDE_TITLES, STAGE_META, build_catalog, build_portal


class TestDocsIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]

    def test_all_12_stage_readmes_are_complete(self) -> None:
        for _, dirname, _, _ in STAGE_META:
            readme = self.root / dirname / "README.md"
            self.assertTrue(readme.exists(), f"缺少 {readme}")
            text = readme.read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertGreaterEqual(len(lines), 45, f"{dirname}/README.md 内容过于单薄 ({len(lines)} 行)")
            for marker in ("学习目标", "目录与文件职责", "运行", "验收标准"):
                self.assertIn(marker, text, f"{dirname}/README.md 缺少关键章节: {marker}")

    def test_all_global_guides_exist_and_non_empty(self) -> None:
        for fname in GUIDE_TITLES:
            guide = self.root / "docs" / "guides" / fname
            self.assertTrue(guide.exists(), f"缺少专题指南 {guide}")
            self.assertGreater(len(guide.read_text(encoding="utf-8")), 500)

    def test_portal_catalog_syncs_all_stages_and_guides(self) -> None:
        cat = build_catalog(self.root)
        self.assertEqual(len(cat["stages"]), 12)
        self.assertEqual(len(cat["guides"]), len(GUIDE_TITLES))
        self.assertEqual(len(cat["overview_docs"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_html = Path(tmp) / "docs" / "index.html"
            build_portal(out_html)
            self.assertTrue(out_html.exists())
            catalog_js = out_html.parent / "data" / "catalog.js"
            self.assertTrue(catalog_js.exists())
            raw = catalog_js.read_text(encoding="utf-8")
            self.assertTrue(raw.startswith("window.TOKEN_PHYSICS_CATALOG = "))
            parsed = json.loads(raw[len("window.TOKEN_PHYSICS_CATALOG = ") : -2])
            self.assertEqual(len(parsed["stages"]), 12)


if __name__ == "__main__":
    unittest.main()
