# Stage 12: 作品集、基准测试与公开拆解 (`p12_pareto_teardown`)

提供标准化三引擎启动脚本（vLLM / SGLang / TensorRT-LLM）、3 套标准工作负载画像、帕累托前沿筛选算法与 SVG 绘图器，以及可复现方法论与自托管集群拆解模板。

```bash
# 运行帕累托前沿分析并生成 3 条标准负载对比 SVG
python3 p12_pareto_teardown/benchmark_suite/sweep_concurrency.py
```
