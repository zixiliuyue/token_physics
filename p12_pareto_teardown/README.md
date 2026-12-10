# Stage 12：作品集、基准测试与公开拆解 (`p12_pareto_teardown`)

> **第一性原理**：工程界不相信没有前置条件的“全面最快”。在固定硬件、固定权重与固定 SLO 约束下，绘制出 **Cost ($/1M tokens) vs TTFT vs Throughput** 的帕累托前沿，并用可复现脚本让任何人能跑出同样数据，才是推理工程师最有力的简历。

---

## 学习目标 & 前置依赖

1. **三引擎标准化对照**：固定模型与量化配置，对比 **vLLM / SGLang / TensorRT-LLM** 启动脚本。
2. **三套典型生产负载**：短对话 (`short_chat`)、长上下文前缀复用 (`long_rag_prefix`)、高并发结构化输出 (`agent_structured_json`)。
3. **三维帕累托前沿与 SVG 绘图**：过滤被严格支配的劣解，高亮真正处于帕累托前沿的引擎组合，并完成自托管 TCO 盈亏平衡拆解。
4. **前置**：Stage 1–11 全部技术积累。

---

## 帕累托三维优化空间

```text
  吞吐量 (tok/s) ▲
                 │        ★ TensorRT-LLM (c=32)
                 │      ★ SGLang (c=16, 前缀命中)
                 │    ★ vLLM (c=4)
                 │      ○ 被支配点 (更慢且更贵，被前沿淘汰)
                 └──────────────────────────────► TTFT P95 (ms, 越左越快)
                 (每个点附带单位成本 $/1M output tokens)
```

---

## 目录与文件职责

```text
p12_pareto_teardown/
├── engines/
│   ├── run_vllm.sh                          # 固定超参启动 vLLM 对照服务
│   ├── run_sglang.sh                        # 固定超参启动 SGLang (RadixAttention)
│   └── run_trtllm.sh                        # 固定超参启动 TensorRT-LLM
├── benchmark_suite/
│   ├── workload_profiles.py                 # 3 套标准负载画像与 TTFT/ITL SLO 定义
│   ├── pareto_plotter.py                    # 三维帕累托支配过滤算法与 SVG 绘图器
│   └── sweep_concurrency.py                 # 离线标定基线 + --url 在线 HTTP 并发压测器
├── reports/
│   ├── BENCHMARK_METHODOLOGY.md             # 公平对照与 Goodput 核算方法论
│   ├── TEARDOWN_VLLM_SGLANG_TRT.md          # 三大引擎拆解文章模板
│   └── SELF_HOSTED_CLUSTER_TEARDOWN.md      # 三档自托管拓扑与月度 TCO 盈亏平衡拆解
└── tests/test_pareto_frontier.py            # 支配点过滤算法与 3 张 SVG 生成单测
```

---

## 运行方式

```bash
# 1. 生成 3 套标准负载帕累托参考 SVG（无卡可跑）
PYTHONPATH=. python3 p12_pareto_teardown/benchmark_suite/sweep_concurrency.py --out-dir docs/assets

# 2. 对真实运行的引擎 HTTP 服务（或 Stage 10 网关）执行在线压测
PYTHONPATH=. python3 p12_pareto_teardown/benchmark_suite/sweep_concurrency.py \
    --url http://127.0.0.1:8001/v1/chat/completions --model Qwen/Qwen2.5-7B-Instruct-AWQ --engine vLLM --concurrency 8
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `test_pareto_dominance_filtering` 确认严格被支配测试点不会混入前沿列表。
- [ ] `sweep_concurrency.py` 成功输出 3 条完整帕累托曲线 SVG 并嵌入 `docs/index.html`。
- **挑战**：在 RTX 5060 Ti 16GB 上分别用 `run_vllm.sh` 和 `run_sglang.sh` 拉起 `Qwen2.5-7B-Instruct-AWQ`，跑完 `c=1,4,16,32` 并把真实图表填入 `TEARDOWN_VLLM_SGLANG_TRT.md`。
