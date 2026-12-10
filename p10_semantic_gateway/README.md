# Stage 10：AI 网关、路由与可靠性 (`p10_semantic_gateway`)

> **第一性原理**：最快、最便宜的推理，就是你从未触及 GPU 的那一次。通过 `> 98%` 相似度语义缓存、复杂度与会话亲和路由、令牌桶限流与熔断回退链，把边缘成本和故障半径压到最低。

---

## 学习目标 & 前置依赖

1. **高安全语义缓存**：不仅判断余弦相似度 `>= 0.98`，还强制按 `model + system_prompt` 做命名空间隔离，并对高温度/实时查询旁路。
2. **智能体感知路由**：按复杂度把简单请求分流给小模型、难题给前沿模型，同时按 `session_id` 一致性哈希锁定后端以最大化 Prefix Cache。
3. **混沌工程与 OpenAI HTTP 服务**：内置零依赖标准库 HTTP 网关与 `/chaos/toggle-503` 开关，直接与 Stage 11 WebGPU 前端联调。

---

## 请求路由与多级回退链

```text
  请求进入 ──► [令牌桶限流 429] ──► [Chaos 503?] ──► [语义缓存 >0.98] ──(命中)──► 零 GPU 返回 (<5ms)
                                                             │ (未命中)
                                                             ▼
                                       [SmartRouter 复杂度 + 会话一致性哈希]
                                                             │
                                                             ▼
                              primary-cloud ──(熔断)──► fallback-backup ──(全挂)──► 返回 HTTP 503 触发端侧回退
```

---

## 目录与文件职责

```text
p10_semantic_gateway/
├── gateway/
│   ├── semantic_cache.py          # 3-gram 向量嵌入（可换 bge/e5）、命名空间隔离与旁路策略
│   ├── smart_router.py            # 复杂度分级 + session_id 一致性哈希路由
│   ├── reliability.py             # TokenBucketRateLimiter 限流 + CircuitBreaker 熔断器
│   ├── telemetry_middleware.py    # TTFT/ITL SLO 统计与 Chaos 503 状态开关
│   └── main.py                    # AIGateway 核心 + 零依赖 OpenAI 兼容 HTTP 服务端
├── bench/
│   ├── cache_precision_eval.py    # 0.90/0.95/0.98/0.99 阈值误命中率对比
│   └── chaos_test.py              # 故障注入验证主备切换与 503 降级
└── tests/test_gateway_routing.py  # 缓存隔离、限流、会话亲和与混沌测试单测
```

---

## 运行方式

```bash
# 1. 启动零依赖 OpenAI 兼容 HTTP 网关（供 Stage 11 WebGPU 页面直接连接）
PYTHONPATH=. python3 -m p10_semantic_gateway.gateway.main --serve --port 8000

# 2. 运行混沌故障注入测试与缓存阈值评估（无 GPU 可跑）
PYTHONPATH=. python3 p10_semantic_gateway/bench/chaos_test.py
PYTHONPATH=. python3 p10_semantic_gateway/bench/cache_precision_eval.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `cache_precision_eval.py` 在 `0.98` 阈值下实现精确复用命中且相似但核心参数不同的问题 `false_positives == 0`。
- [ ] `test_live_http_gateway_503_toggle_and_pareto_sweep` 验证在线调用 `/chaos/toggle-503` 后网关稳定返回 HTTP 503。
- **挑战**：把 `simple_char_ngram_embedding` 替换为本地 `sentence-transformers` 小模型，并在真实多轮问答集上重测 `0.98` 阈值误命中率。
