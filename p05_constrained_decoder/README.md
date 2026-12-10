# Stage 5: 服务引擎与约束解码 (`p05_constrained_decoder`)

实现迭代级连续批处理调度器（Continuous Batching）、Token 级 JSON/Pydantic 语法约束掩码引擎，以及 vLLM (`xgrammar`) / SGLang (Jump-Forward FSM) / TGI (`outlines`) / TensorRT-LLM 约束解码对比。

```bash
python3 p05_constrained_decoder/bench/schema_compliance_eval.py
```
