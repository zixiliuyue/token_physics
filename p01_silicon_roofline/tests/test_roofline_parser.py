"""Stage 1 Roofline 与 Linux 内存探针单元测试。"""

import tempfile
import unittest
from pathlib import Path

from common.hardware_profiles import get_profile
from common.roofline import diagnose_point, render_roofline_svg
from p01_silicon_roofline.scripts.linux_mem_probe import collect_linux_probe
from p01_silicon_roofline.scripts.plot_roofline import default_demo_points


class TestStage1Roofline(unittest.TestCase):
    def test_demo_points_classify_correctly_on_5060ti(self) -> None:
        profile = get_profile("rtx_5060_ti_16g")
        pts = default_demo_points()
        diags = [diagnose_point(profile, pt) for pt in pts]
        self.assertEqual(diags[0].bottleneck, "memory_bound")
        self.assertEqual(diags[-1].bottleneck, "compute_bound")
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / "test_5060ti.svg"
            svg = render_roofline_svg(profile, pts, output_path=svg_path)
            self.assertTrue(svg_path.exists())
            self.assertIn("RTX 5060 Ti", svg)

    def test_linux_probe_runs_cleanly(self) -> None:
        info = collect_linux_probe()
        self.assertGreaterEqual(info["cpu_count"], 1)
        self.assertGreater(info["host_memcpy_gbps"], 0.0)


if __name__ == "__main__":
    unittest.main()
