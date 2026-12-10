# Stage 6：推测解码与高级并行 (`p06_speculative_bench`)

> **第一性原理**：Decode 受显存带宽限制，因此目标模型一次前向同时验证 $K+1$ 个 Token，耗时与单独生成 1 个 Token 几乎相同。利用小草稿模型提议、目标模型一次验证，可在**零数学分布退化**前提下冲刺 2x 解码加速。

---

## 学习目标 & 前置依赖

1. **无偏拒绝采样**：掌握随机与贪婪两套验证算法，保证输出严格同分布于目标模型。
2. **KV 回滚与自适应 $K$**：一旦草稿第 $m$ 位被拒，必须精确截断双方末尾废弃 KV 槽位并动态调节草稿步数。
3. **Medusa / EAGLE 与多维并行**：实现树状注意力可见性掩码原型，建模 TP / PP / EP / Ulysses·Ring 序列并行通信开销。
4. **前置**：Stage 2（Decode Memory-bound 特性）；`cuda_learning` Day 55 (Speculative Decoding)。

---

## 投机验证与 KV 回滚核心逻辑

```text
  3B 草稿提议 K=4 个 token: [t1, t2, t3, t4]  ──► 70B 目标单次前向计算 P(t1..t4, t5_bonus)
                                                        │
        ┌── 若在第 3 个被拒 (t3 != target) ──────────────┤
        ▼                                               ▼
  截断双方 KV 长度回到 t2 位置，从 norm(max(0, p-q)) 重采样修正 token_3'，共推进 3 个 token
```

---

## 目录与文件职责

```text
p06_speculative_bench/
├── spec_decode/
│   ├── rejection_sampler.py         # 严格无偏拒绝采样（Greedy & Stochastic）
│   ├── target_draft_runner.py       # Draft-Target 协同循环、KV 回滚与自适应 K 调节
│   ├── medusa_eagle_sim.py          # Medusa/EAGLE 树状草稿 Tree Attention Mask 生成器
│   └── parallelism_analyzer.py      # TP / PP / EP / 序列并行（SP）显存与通信字节建模
├── bench/acceptance_profiler.py     # 按任务类型（代码补全 vs 创意写作）记录逐请求接受率 α
└── tests/test_rejection_sampling.py # 万次蒙特卡洛分布对齐检验、贪婪对齐与树掩码单测
```

---

## 运行方式

```bash
# 运行分场景接受率剖析（代码补全高接受率自动拉高 K，创意写作自动收缩 K）
PYTHONPATH=. python3 p06_speculative_bench/bench/acceptance_profiler.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `test_stochastic_rejection_sampling_preserves_target_distribution` 在 12,000 次采样后经验分布与目标分布 $p$ 误差 `< 0.02`。
- [ ] `acceptance_profiler.py` 清晰展示 `code_completion` 接受率与每步有效产出高于 `creative_writing`。
- **挑战**：在 5060 Ti 16GB 上挂接本地 `Qwen2.5-0.5B`（草稿）+ `Qwen2.5-7B-INT4`（目标）验证真实壁钟时间加速比。
