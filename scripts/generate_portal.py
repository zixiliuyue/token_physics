"""生成离线零依赖 TokenPhysics 文档与基准可视化门户 (docs/data/catalog.js + docs/index.html)。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.hardware_profiles import get_profile
from common.roofline import render_roofline_svg
from p01_silicon_roofline.scripts.plot_roofline import default_demo_points
from p12_pareto_teardown.benchmark_suite.sweep_concurrency import run_all_pareto_sweeps

STAGE_META = [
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

GUIDE_TITLES: Dict[str, str] = {
    "INFERENCE_CHEATSHEET.md": "核心公式与硬件参数速查表",
    "CUDA_PYTHON_BRIDGE_GUIDE.md": "CUDA .cu ↔ Python 交互原理",
    "RTX5060TI_SETUP_AND_PITFALLS.md": "RTX 5060 Ti 部署与避坑指南",
    "STAGE_CHECKLISTS.md": "12 阶段通关自检与面试拆解",
    "GLOSSARY.md": "推理工程术语与指标词典",
}


def build_catalog(root: Path) -> dict:
    """扫描全仓文档与源码元数据，构建离线门户所需的纯 JSON 索引。"""
    guides: List[dict] = []
    guides_dir = root / "docs" / "guides"
    for fname, title in GUIDE_TITLES.items():
        p = guides_dir / fname
        if p.exists():
            guides.append({
                "id": f"guide:{fname}",
                "filename": fname,
                "title": title,
                "path": f"docs/guides/{fname}",
                "markdown": p.read_text(encoding="utf-8"),
            })

    stages: List[dict] = []
    for stage_label, dirname, title, summary in STAGE_META:
        sdir = root / dirname
        readme_path = sdir / "README.md"
        cu_files = [str(f.relative_to(root)) for f in sorted(sdir.rglob("*.cu"))]
        py_files = [str(f.relative_to(root)) for f in sorted(sdir.rglob("*.py")) if "__pycache__" not in f.parts]
        stages.append({
            "id": dirname,
            "stage": stage_label,
            "title": title,
            "summary": summary,
            "cu_files": cu_files,
            "py_count": len(py_files),
            "readme_path": f"{dirname}/README.md",
            "markdown": readme_path.read_text(encoding="utf-8") if readme_path.exists() else "",
        })

    overview_docs = []
    for rel in ("README.md", "IMPLEMENTATION.md"):
        p = root / rel
        if p.exists():
            overview_docs.append({
                "id": f"root:{rel}",
                "title": "项目总览 README" if rel == "README.md" else "12 阶段架构规范 IMPLEMENTATION",
                "path": rel,
                "markdown": p.read_text(encoding="utf-8"),
            })

    return {
        "project": "TokenPhysics",
        "target_gpu": "RTX 5060 Ti 16GB (sm_120)",
        "overview_docs": overview_docs,
        "guides": guides,
        "stages": stages,
        "charts": [
            {"title": "Stage 1 · RTX 5060 Ti Roofline 基线", "src": "assets/roofline_5060ti_baseline.svg"},
            {"title": "Stage 12 · Short Chat 帕累托曲线", "src": "assets/pareto_short_chat.svg"},
            {"title": "Stage 12 · Long RAG Prefix 帕累托曲线", "src": "assets/pareto_long_rag_prefix.svg"},
            {"title": "Stage 12 · Agent JSON 帕累托曲线", "src": "assets/pareto_agent_structured_json.svg"},
        ],
    }


def render_portal_html() -> str:
    """生成零外部依赖、双栏布局、支持检索/进度打卡/内置 Markdown 阅读与图表展示的静态门户。"""
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TokenPhysics · 12 阶段推理工程文档与基准门户</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1120;
      --panel: #111827;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); display: flex; min-height: 100vh; }
    aside { width: 310px; flex-shrink: 0; background: var(--panel); border-right: 1px solid var(--border); padding: 16px; overflow-y: auto; max-height: 100vh; position: sticky; top: 0; }
    main { flex: 1; padding: 28px 36px; max-width: 1040px; overflow-x: hidden; }
    h1.brand { font-size: 18px; margin: 0 0 4px; color: #f8fafc; }
    .meta { font-size: 12px; color: var(--muted); margin-bottom: 12px; }
    #search-box { width: 100%; padding: 8px 10px; border-radius: 4px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 13px; margin-bottom: 12px; }
    .progress-bar { font-size: 12px; color: var(--muted); margin-bottom: 14px; display: flex; justify-content: space-between; }
    .sec-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 14px 0 6px; }
    .nav-item { display: flex; align-items: center; gap: 8px; padding: 6px 8px; border-radius: 4px; cursor: pointer; font-size: 13px; color: var(--text); border: 1px solid transparent; }
    .nav-item:hover { background: #1e293b; }
    .nav-item.active { background: #0c4a6e; border-color: #0284c7; color: #f8fafc; }
    .nav-item input[type="checkbox"] { accent-color: var(--ok); cursor: pointer; }
    .badge { font-size: 11px; padding: 1px 6px; border-radius: 3px; background: #1e293b; color: var(--accent); margin-left: auto; }
    .doc-body h1, .doc-body h2, .doc-body h3 { color: #f8fafc; border-bottom: 1px solid var(--border); padding-bottom: 6px; margin-top: 24px; }
    .doc-body h1 { font-size: 24px; margin-top: 0; }
    .doc-body h2 { font-size: 18px; }
    .doc-body h3 { font-size: 15px; border-bottom: none; }
    .doc-body p, .doc-body li { font-size: 14px; line-height: 1.65; color: #cbd5e1; }
    .doc-body blockquote { margin: 12px 0; padding: 10px 14px; border-left: 3px solid var(--accent); background: #0f172a; color: #e2e8f0; }
    .doc-body pre { background: #020617; border: 1px solid var(--border); border-radius: 4px; padding: 12px; overflow-x: auto; font-size: 13px; line-height: 1.45; }
    .doc-body code { font-family: ui-monospace, SFMono-Regular, monospace; color: #a5f3fc; font-size: 13px; }
    .doc-body table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 13px; }
    .doc-body th, .doc-body td { border: 1px solid var(--border); padding: 8px 10px; text-align: left; }
    .doc-body th { background: #0f172a; color: var(--accent); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; margin-top: 16px; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 12px; }
    .card h4 { margin: 0 0 8px; font-size: 14px; color: #e2e8f0; }
    .card img { width: 100%; height: auto; display: block; border-radius: 4px; }
    @media (max-width: 860px) { body { flex-direction: column; } aside { width: 100%; max-height: none; position: static; } }
  </style>
</head>
<body>
  <aside>
    <h1 class="brand">TokenPhysics</h1>
    <div class="meta">12 阶段推理工程全栈文档门户</div>
    <input id="search-box" type="search" placeholder="搜索阶段、公式、算子、关键词..." />
    <div class="progress-bar">
      <span>学习打卡进度</span>
      <strong id="progress-text">0 / 12</strong>
    </div>
    <div id="nav-root"></div>
  </aside>
  <main id="content-root"></main>
  <script src="data/catalog.js"></script>
  <script>
    const cat = window.TOKEN_PHYSICS_CATALOG;
    const STORAGE_KEY = "tp_stage_done_v1";
    let doneSet = new Set(JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]"));
    let activeId = "charts";

    function esc(s) {
      return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function renderMarkdown(md) {
      const lines = md.split(/\\r?\\n/);
      let out = [];
      let inCode = false;
      let codeBuf = [];
      let inList = false;
      let tableRows = [];

      function flushList() {
        if (inList) { out.push("</ul>"); inList = false; }
      }
      function flushTable() {
        if (!tableRows.length) return;
        let html = "<table><thead><tr>";
        tableRows[0].forEach(c => html += `<th>${inlineFmt(c)}</th>`);
        html += "</tr></thead><tbody>";
        for (let i = 1; i < tableRows.length; i++) {
          if (tableRows[i].every(c => /^[:\\-\\s]+$/.test(c))) continue;
          html += "<tr>" + tableRows[i].map(c => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
        }
        html += "</tbody></table>";
        out.push(html);
        tableRows = [];
      }
      function inlineFmt(txt) {
        return esc(txt)
          .replace(/`([^`]+)`/g, "<code>$1</code>")
          .replace(/\\*\\*([^*]+)\\*\\*/g, "<strong>$1</strong>")
          .replace(/\\[([^\\]]+)\\]\\(([^)]+)\\)/g, "<a href=\\"$2\\" style=\\"color:#38bdf8\\">$1</a>");
      }

      for (const raw of lines) {
        if (raw.trim().startsWith("```")) {
          flushList(); flushTable();
          if (inCode) {
            out.push("<pre><code>" + esc(codeBuf.join("\\n")) + "</code></pre>");
            codeBuf = []; inCode = false;
          } else {
            inCode = true;
          }
          continue;
        }
        if (inCode) { codeBuf.push(raw); continue; }
        if (raw.trim().startsWith("|") && raw.trim().endsWith("|")) {
          flushList();
          const cells = raw.trim().slice(1, -1).split("|").map(x => x.trim());
          tableRows.push(cells);
          continue;
        } else {
          flushTable();
        }
        if (/^---+$/.test(raw.trim())) { flushList(); out.push("<hr style='border-color:#1e293b'/>"); continue; }
        if (raw.startsWith("### ")) { flushList(); out.push(`<h3>${inlineFmt(raw.slice(4))}</h3>`); continue; }
        if (raw.startsWith("## ")) { flushList(); out.push(`<h2>${inlineFmt(raw.slice(3))}</h2>`); continue; }
        if (raw.startsWith("# ")) { flushList(); out.push(`<h1>${inlineFmt(raw.slice(2))}</h1>`); continue; }
        if (raw.startsWith("> ")) { flushList(); out.push(`<blockquote>${inlineFmt(raw.slice(2))}</blockquote>`); continue; }
        if (/^[-*]\\s+/.test(raw.trim()) || /^\\d+\\.\\s+/.test(raw.trim())) {
          if (!inList) { out.push("<ul>"); inList = true; }
          const body = raw.trim().replace(/^([-*]|\\d+\\.)\\s+/, "");
          out.push(`<li>${inlineFmt(body)}</li>`);
          continue;
        }
        flushList();
        if (raw.trim()) out.push(`<p>${inlineFmt(raw)}</p>`);
      }
      flushList(); flushTable();
      return out.join("\\n");
    }

    function updateProgressUI() {
      document.getElementById("progress-text").textContent = `${doneSet.size} / ${cat.stages.length}`;
    }

    function renderNav(filterText = "") {
      const q = filterText.trim().toLowerCase();
      const root = document.getElementById("nav-root");
      let html = `<div class="sec-title">概览与图表</div>`;
      html += `<div class="nav-item ${activeId === "charts" ? "active" : ""}" data-id="charts">基准看板 · Roofline & Pareto</div>`;
      for (const d of cat.overview_docs) {
        if (q && !(d.title + d.markdown).toLowerCase().includes(q)) continue;
        html += `<div class="nav-item ${activeId === d.id ? "active" : ""}" data-id="${d.id}">${esc(d.title)}</div>`;
      }

      html += `<div class="sec-title">专题指南 (docs/guides)</div>`;
      for (const g of cat.guides) {
        if (q && !(g.title + g.markdown).toLowerCase().includes(q)) continue;
        html += `<div class="nav-item ${activeId === g.id ? "active" : ""}" data-id="${g.id}">${esc(g.title)}</div>`;
      }

      html += `<div class="sec-title">12 阶段实战 (p01~p12)</div>`;
      for (const s of cat.stages) {
        if (q && !(s.stage + s.title + s.summary + s.markdown).toLowerCase().includes(q)) continue;
        const checked = doneSet.has(s.id) ? "checked" : "";
        const cuBadge = s.cu_files.length ? `<span class="badge">${s.cu_files.length} .cu</span>` : "";
        html += `<div class="nav-item ${activeId === s.id ? "active" : ""}" data-id="${s.id}">
          <input type="checkbox" data-done="${s.id}" ${checked} />
          <span>${esc(s.stage)} · ${esc(s.title)}</span>${cuBadge}
        </div>`;
      }
      root.innerHTML = html;

      root.querySelectorAll(".nav-item").forEach(el => {
        el.addEventListener("click", (ev) => {
          if (ev.target.tagName === "INPUT") return;
          activeId = el.getAttribute("data-id");
          renderNav(document.getElementById("search-box").value);
          renderMain();
        });
      });
      root.querySelectorAll("input[data-done]").forEach(cb => {
        cb.addEventListener("change", () => {
          const sid = cb.getAttribute("data-done");
          if (cb.checked) doneSet.add(sid); else doneSet.delete(sid);
          localStorage.setItem(STORAGE_KEY, JSON.stringify([...doneSet]));
          updateProgressUI();
        });
      });
    }

    function renderMain() {
      const main = document.getElementById("content-root");
      if (activeId === "charts") {
        const cards = cat.charts.map(c => `<div class="card"><h4>${esc(c.title)}</h4><img src="${c.src}" alt="${esc(c.title)}" /></div>`).join("");
        main.innerHTML = `<div class="doc-body"><h1>TokenPhysics 离线门户与基准看板</h1><p>目标基线：<code>${esc(cat.target_gpu)}</code> · 已收录 <strong>${cat.stages.length}</strong> 个阶段文档与 <strong>${cat.guides.length}</strong> 份工程指南。点击左侧任意条目可直接阅读完整 Markdown 文档。</p><div class="grid">${cards}</div></div>`;
        return;
      }
      const allDocs = [...cat.overview_docs, ...cat.guides, ...cat.stages];
      const doc = allDocs.find(d => d.id === activeId);
      if (!doc) return;
      main.innerHTML = `<div class="doc-body">${renderMarkdown(doc.markdown)}</div>`;
      window.scrollTo({ top: 0 });
    }

    document.getElementById("search-box").addEventListener("input", (e) => renderNav(e.target.value));
    updateProgressUI();
    renderNav();
    renderMain();
  </script>
</body>
</html>
"""


def build_portal(out_html: Path) -> Path:
    assets_dir = out_html.parent / "assets"
    data_dir = out_html.parent / "data"
    assets_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    profile = get_profile("rtx_5060_ti_16g")
    render_roofline_svg(profile, default_demo_points(), output_path=assets_dir / "roofline_5060ti_baseline.svg")
    run_all_pareto_sweeps(out_dir=assets_dir)

    catalog = build_catalog(_ROOT)
    catalog_js = data_dir / "catalog.js"
    catalog_js.write_text(
        "window.TOKEN_PHYSICS_CATALOG = " + json.dumps(catalog, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_portal_html(), encoding="utf-8")
    return out_html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成离线门户 docs/index.html 与 docs/data/catalog.js")
    parser.add_argument("--out", type=Path, default=_ROOT / "docs" / "index.html")
    args = parser.parse_args()
    p = build_portal(args.out)
    print(f"[OK] 已生成离线门户与文档目录: {p}")
