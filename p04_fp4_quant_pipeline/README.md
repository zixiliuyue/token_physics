# Stage 4: 大规模量化与压缩 (`p04_fp4_quant_pipeline`)

覆盖 FP4 (E2M1 分组量化)、FP8、INT8 (SmoothQuant W8A8)、AWQ/GPTQ、2:4 半结构化稀疏、逐层混合精度服务，以及跨模型系列（Dense vs MoE）在困惑度与延迟/显存间的数学权衡。

```bash
python3 p04_fp4_quant_pipeline/bench/vllm_quant_bench.py
```
