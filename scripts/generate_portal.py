"""生成离线零依赖 TokenPhysics 作品集与基准可视化门户 (docs/index.html)。"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.hardware_profiles import get_profile
from common.roofline import render_roofline_svg
from p01_silicon_roofline.scripts.plot_roofline import default_demo_points
from p12_pareto_teardown.benchmark_suite.sweep_concurrency import run_all_pareto_sweeps

STAGES = [
    ("Stage 1", "p01_silicon_roofline", "CUDA Roofline & WMMA 张量核心", "float4 带宽 + FMA + WMMA FP16 + Rust mlock + Linux 探针"),
    ("Stage 2", "p02_kv_anatomy_calc", "70B/128K KV 计算器与长上下文剖析", "精确 KV 公式、Prefill/Decode 算术强度、RoPE/Ring 切分"),
    ("Stage 3", "p03_tiered_kv_offloader", "GPU→CPU→NVMe 分级 KV 卸载器", "PagedAttention、Chunked Prefill、双流 Pinned DMA 异步预取"),
    ("Stage 4", "p04_fp4_quant_pipeline", "FP4 校准、GEMV 算子与困惑度流水线", "uint4 向量化 FP4 GEMV、SmoothQuant、2:4 稀疏与混合精度"),
    ("Stage 5", "p05_constrained_decoder", "连续批处理与 Token 级约束解码", "CFG/JSON 增量状态机 + uint32 GPU 位掩码原生算子"),
    ("Stage 6", "p06_speculative_bench", "投机解码与高级并行剖析", "无偏拒绝采样、KV 回滚、Medusa 树状验证、TP/PP/EP/SP"),
    ("Stage 7", "p07_triton_kernel_opt", "Triton 与手写 CUDA 融合内核对比", "float4 Warp-Shuffle RMSNorm、Online Softmax、FA-3 & CUDA Graph"),
    ("Stage 8", "p08_pd_disaggregation", "Prefill / Decode 分离集群与 RDMA", "P:D 配比求解、MoE EP All-to-All、环回链路抖动仿真"),
    ("Stage 9", "p09_keda_finops_scaler", "KEDA 队列扩缩容与 Spot FinOps", "pending_tokens 指标、优雅排空状态机、每租户 $/1M tokens"),
    ("Stage 10", "p10_semantic_gateway", "语义缓存（>98%）与混沌 AI 网关", "零依赖 OpenAI HTTP 网关、命名空间隔离、限流熔断与 503 注入"),
    ("Stage 11", "p11_edge_fallback", "WebGPU / MLX / llama.cpp 边缘回退", "云端 503 无缝降级端侧 3B 量化模型 + 移动端内存预算"),
    ("Stage 12", "p12_pareto_teardown", "帕累托基准测试与自托管拆解", "3 套标准负载前沿曲线、SSE 在线压测与集群 TCO 分析"),
]


def build_portal(out_html: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    assets_dir = out_html.parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    profile = get_profile("rtx_5060_ti_16g")
    roofline_svg = assets_dir / "roofline_5060ti_baseline.svg"
    render_roofline_svg(profile, default_demo_points(), output_path=roofline_svg)
    run_all_pareto_sweeps(out_dir=assets_dir)

    rows_html = "\n".join(
        f"<tr><td><strong>{html.escape(s)}</strong></td>"
        f"<td><code>{html.escape(d)}/</code></td>"
        f"<td>{html.escape(t)}</td>"
        f"<td>{html.escape(desc)}</td></tr>"
        for s, d, t, desc in STAGES
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>TokenPhysics · 12 阶段推理工程系统门户</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 28px; background: #0b1120; color: #e2e8f0; line-height: 1.55; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin-top: 0; font-size: 26px; color: #f8fafc; }}
    .sub {{ color: #94a3b8; margin-bottom: 24px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 18px 0 32px; background: #111827; border: 1px solid #1e293b; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #1e293b; font-size: 14px; }}
    th {{ background: #0f172a; color: #38bdf8; }}
    code {{ color: #a5f3fc; font-family: ui-monospace, monospace; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }}
    .card {{ background: #111827; border: 1px solid #1e293b; border-radius: 6px; padding: 14px; }}
    .card h3 {{ margin: 0 0 10px; font-size: 15px; color: #cbd5e1; }}
    .card img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>TokenPhysics — 从硅片物理到每 Token 单位经济学</h1>
    <p class="sub">目标开发硬件基线：RTX 5060 Ti 16GB (<code>sm_120</code>, 448 GB/s GDDR7) · 12 阶段全栈推理工程体系</p>
    <table>
      <thead><tr><th>阶段</th><th>目录</th><th>核心项目</th><th>关键实现</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
    <h2>离线基准可视化（参考基线，实机可通过脚本替换为实测 SVG）</h2>
    <div class="grid">
      <div class="card"><h3>Stage 1 · RTX 5060 Ti Roofline 基线</h3><img src="assets/roofline_5060ti_baseline.svg" alt="Roofline SVG" /></div>
      <div class="card"><h3>Stage 12 · Short Chat 帕累托曲线</h3><img src="assets/pareto_short_chat.svg" alt="Short Chat Pareto" /></div>
      <div class="card"><h3>Stage 12 · Long RAG Prefix 帕累托曲线</h3><img src="assets/pareto_long_rag_prefix.svg" alt="Long RAG Pareto" /></div>
      <div class="card"><h3>Stage 12 · Agent JSON 帕累托曲线</h3><img src="assets/pareto_agent_structured_json.svg" alt="Agent JSON Pareto" /></div>
    </div>
  </div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    return out_html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成离线门户 docs/index.html")
    parser.add_argument("--out", type=Path, default=Path("docs/index.html"))
    args = parser.parse_args()
    p = build_portal(args.out)
    print(f"[OK] 已生成离线门户: {p}")
