# Stage 2：Transformer 推理剖析 (`p02_kv_anatomy_calc`)

> **第一性原理**：部署前先用数学算出显存和算术强度天花板，而不是上线 OOM 后再盲目调 `gpu_memory_utilization`。

---

## 学习目标 & 前置依赖

1. **KV 显存精准建模**：推导并实现 MHA / GQA / MQA 在任意层数、序列长度、Batch 与精度下的 KV Cache 计算。
2. **Prefill vs Decode 物理剖析**：定量证明为何 Prefill 受算力限制、Decode 受显存带宽限制。
3. **长上下文与 MoE 扩展**：对比 $O(S^2)$ 注意力矩阵爆炸 vs FlashAttention $O(S)$，计算 RoPE/YaRN 缩放倍率和 Ring Attention 最小卡数。
4. **前置**：Stage 1 Roofline 模型。

---

## 核心公式与数据流

$$M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot S_{\text{total}} \cdot B \cdot \text{bytes\_per\_elem}$$

```text
  Llama-3-70B (80层, 64Q / 8KV, d_head=128, FP16) 在 128K 上下文:
  ├─ 单 Token KV = 2 * 80 * 8 * 128 * 2 = 320 KiB/token
  └─ 128K 总 KV  = 131,072 * 320 KiB = 40 GiB (+ 分页碎片 ~4% ≈ 41.6 GiB)

  RTX 5060 Ti 16GB 实操对照 (Qwen2.5-7B, FP4 权重 + FP8 KV):
  └─ 权重 ~4.2 GiB + 16K(Batch=2) KV ~1.8 GiB + 上下文 0.65 GiB = ~6.7 GiB (稳稳装入 16GB)
```

---

## 目录与文件职责

```text
p02_kv_anatomy_calc/
├── cli.py                            # CLI 计算器入口，输出显存拆解、算术强度与长上下文扩展表
├── kv_calc/
│   ├── model_specs.py                # Llama-3-70B/70B-MHA、Qwen2.5-3B/7B、Mixtral-8x7B + HF config.json 解析
│   ├── memory_estimator.py           # 权重 + KV（含块碎片）+ 激活 + CUDA 上下文显存估算
│   ├── long_context_scaling.py       # 4K→1M 增长表（O(S²) vs O(S)、RoPE/YaRN、Ring 卡数）
│   ├── arithmetic_intensity.py       # Prefill/Decode 算术强度与单步理论耗时预测
│   └── verify_runtime.py             # 在有卡环境真分配 KV 张量并对比 nvidia-smi 增长斜率
└── tests/test_kv_math.py             # 70B 128K、5060Ti 适配、Prefill/Decode 分类与斜率单测
```

---

## 运行方式与示例输出

```bash
# 1. 算例一：70B 80层在 128K FP16 下的 KV 占用（40 GiB）与 H100/5060Ti 适配判定
PYTHONPATH=. python3 p02_kv_anatomy_calc/cli.py --model llama3_70b --seq-len 131072 --batch 1 --kv-dtype fp16

# 2. 算例二：RTX 5060 Ti 16GB 实跑 sweet-spot（Qwen2.5-7B FP4 + FP8 KV, 16K ctx）
PYTHONPATH=. python3 p02_kv_anatomy_calc/cli.py --model qwen25_7b --seq-len 16384 --batch 2 --weight-dtype fp4 --kv-dtype fp8 --gpu rtx_5060_ti_16g
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] 验证 `llama3_70b` 128K FP16 单请求 KV 理论值为 `40.00 GiB`，而退化为 MHA (`llama_70b_mha`) 后暴涨至 `320.00 GiB`。
- [ ] 在有 GPU 环境调用 `verify_runtime.py`，验证理论 KV 增长斜率与 `nvidia-smi` 实测误差 `< 5%`。
- **挑战**：用 `spec_from_hf_config` 导入你本地任意模型的 `config.json`，算出它在 RTX 5060 Ti 16GB 下 FP4/FP8 能承受的最大并发 Batch × Context。
