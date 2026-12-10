# Stage 10: AI 网关、路由与可靠性 (`p10_semantic_gateway`)

实现基于向量余弦相似度（默认 `> 0.98`）的零 GPU 语义缓存、复杂性/会话亲和智能路由、令牌桶限流、熔断回退链、TTFT/ITL SLO 可观测性，以及混沌故障注入测试。

```bash
python3 p10_semantic_gateway/bench/chaos_test.py
```
