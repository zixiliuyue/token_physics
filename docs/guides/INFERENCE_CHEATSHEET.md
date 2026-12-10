# 推理工程核心公式与硬件参数速查表

> 本文档汇总 `token_physics` 12 个阶段使用的全部第一性原理公式与主力 GPU 物理天花板（对应源码见 [`common/hardware_profiles.py`](../../common/hardware_profiles.py) 与 [`common/bench_harness/metrics.py`](../../common/bench_harness/metrics.py)）。

---

## 一、GPU 物理规格基准表

| 硬件型号 | 架构 / CC | 显存容量 | 显存带宽 | FP32 算力 | FP16 Tensor | FP8 / FP4 Tensor | 拐点 $I^*_{\text{FP16}}$ | 参考时价 / Spot |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX 5060 Ti 16GB** | Blackwell (`12.0`) | 16 GB GDDR7 | 448 GB/s | 23.7 TFLOPS | 94.8 TFLOPS | 189.6 / 379.2 | **211.6 FLOP/B** | $0.35 / $0.18 |
| **RTX 4090 24GB** | Ada (`8.9`) | 24 GB GDDR6X | 1008 GB/s | 82.6 TFLOPS | 330.0 TFLOPS | 660.0 / — | **327.4 FLOP/B** | $0.69 / $0.39 |
| **L40S 48GB** | Ada (`8.9`) | 48 GB GDDR6 | 864 GB/s | 91.6 TFLOPS | 362.0 TFLOPS | 733.0 / — | **419.0 FLOP/B** | $1.15 / $0.65 |
| **H100 SXM 80GB** | Hopper (`9.0`) | 80 GB HBM3 | 3350 GB/s | 67.0 TFLOPS | 989.0 TFLOPS | 1979.0 / — | **295.2 FLOP/B** | $2.89 / $1.45 |
| **H200 SXM 141GB** | Hopper (`9.0`) | 141 GB HBM3e | 4800 GB/s | 67.0 TFLOPS | 989.0 TFLOPS | 1979.0 / — | **206.0 FLOP/B** | $3.79 / $1.95 |

---

## 二、核心物理与经济学公式

### 1. Roofline 屋顶线模型（Stage 1 & 7）
- **算术强度（Arithmetic Intensity）**：
  $$I = \frac{\text{FLOPs}}{\text{Bytes Transferred (DRAM/HBM)}}$$
- **性能天花板**：
  $$\text{Attainable FLOP/s} = \min\big(\Pi_{\text{peak}},\; I \cdot \beta_{\text{peak}}\big)$$
- **拐点（Ridge Point）**：$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{peak}}}$。Decode 单步算术强度约 $2B$（FP16 下 $B=1$ 时 $I \approx 1$ FLOP/Byte，远低于 $211.6$），因此天然重度 **Memory-bound**。

### 2. KV Cache 显存计算（Stage 2）
$$M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot S_{\text{total}} \cdot B \cdot \text{bytes\_per\_elem}$$
- **70B 经典算例（Llama-3-70B, $L=80, n_{\text{kv}}=8, d_{\text{head}}=128$, FP16=2B）**：
  - 单 Token 占：$2 \times 80 \times 8 \times 128 \times 2 = 327,680\text{ B} = 320\text{ KiB/token}$；
  - $128\text{K}$ ($131,072$) 上下文总 KV = $320\text{ KiB} \times 131,072 = 40\text{ GiB}$。
  - 若是传统 MHA（$n_{\text{kv}}=64$），同配置 KV 暴涨 8 倍至 **$320\text{ GiB}$**。

### 3. 投机解码加速比与无偏采样（Stage 6）
- 设草稿步数 $K$，单步接受率 $\alpha$，草稿步与目标步耗时比 $c$：
  $$\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad \text{Speedup} \approx \frac{1 + \mathbb{E}[\tau]}{1 + K \cdot c}$$
- **无偏拒绝采样条件**：若 $q(x) \le p(x)$ 直接接受；否则以概率 $p(x)/q(x)$ 接受，拒绝时从 $\text{norm}(\max(0, p - q))$ 重采样，严格零质量损失。

### 4. P/D 解耦隐藏条件（Stage 8）
$$\text{KV Transfer Time} = \frac{M_{\text{KV}}}{\text{BW}_{\text{RDMA}}} \ll \text{Decode Time Saved}$$
逐层流水线（Layer-wise Overlap）仅将最后一层 KV 传输暴露在关键路径上。

### 5. 推理单位经济学与 MFU（Stage 9 & 12）
$$\text{MFU} = \frac{2 \cdot N_{\text{active}} \cdot \text{Throughput (tok/s)}}{\Pi_{\text{peak}} \cdot N_{\text{GPU}}}$$
$$\text{Cost per 1M Tokens (\$)} = \frac{\text{Hourly Cluster Cost (\$)} \times 10^6}{3600 \times \text{Effective Throughput (tok/s)}}$$
