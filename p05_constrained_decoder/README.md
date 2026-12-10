# Stage 5：服务引擎与约束解码 (`p05_constrained_decoder`)

> **第一性原理**：智能体需要 100% 确定性的 JSON/Pydantic 输出。靠提示词祈祷或失败重试既慢又脆弱；把上下文无关文法编译为状态机位图，在采样前由 GPU 原地屏蔽非法 Token，才是生产级正解。

---

## 学习目标 & 前置依赖

1. **迭代级连续批处理**：每步释放 `<EOS>` 槽位并立即补入队列请求，彻底消除 Static Batching Padding 浪费。
2. **Token 级语法约束**：实现增量 JSON Schema 状态机，在随机干扰 Logits 下保证 **100% 合法输出**。
3. **GPU 位掩码算子**：将 15 万词表布尔掩码打包为紧凑 `uint32` 位图（传输体积缩至 1/32），由 CUDA 内核原地置 `-INFINITY`。
4. **主流引擎对比**：对照 vLLM (`xgrammar`)、SGLang (Jump-Forward 压缩 FSM)、TGI (`outlines`)、TensorRT-LLM。

---

## 位掩码与连续批处理流程

```text
  Running Batch (异构 Schema: 请求A=JSON Schema, 请求B=自由文本)
        │
        ├─► CPU 状态机增量推进 → 打包 uint32_t bitmask[B, ceil(V/32)] (仅传几百 KB)
        │
        ▼
  GPU 内核 apply_bitmask_logits_kernel (bitmask_logits.cu)
        └─► 若 ((word >> bit) & 1) == 0，原地置 logits[b, v] = -INFINITY → 零显存回传 CPU！
```

---

## 目录与文件职责

```text
p05_constrained_decoder/
├── CMakeLists.txt                   # 编译 libtp_p05_bitmask.so 与 p05_bitmask_bench
├── cuda/bitmask_logits.cu           # GPU 原地 uint32 位掩码屏蔽内核与 Batch=16, V=152K 基准
├── engine/
│   ├── scheduler.py                 # ContinuousBatchScheduler 迭代级槽位复用调度器
│   ├── grammar_fsm.py               # IncrementalJSONPrefixChecker 增量解析与词表掩码生成
│   ├── constrained_sampler.py       # 批内异构 Schema 绑定采样器
│   ├── cuda_bitmask_bridge.py       # bool→uint32 压缩打包与 ctypes C ABI 桥接
│   └── engine_adapters.py           # vLLM / SGLang / TGI / TRT-LLM 请求载荷与架构对比
├── bench/
│   ├── schema_compliance_eval.py    # 200 次随机对抗 Logits 下 100% JSON 合规压测
│   └── overhead_bench.py            # 测量单步 CPU 掩码生成与 uint32 打包开销
└── tests/test_grammar_fsm.py        # 100% 合规、槽位复用、四引擎适配与位图打包单测
```

---

## 编译与运行

```bash
# 1. 在 5060 Ti 实测 Batch=16 × Vocab=152064 单步 GPU 位掩码耗时
./build/p05_constrained_decoder/p05_bitmask_bench

# 2. 运行随机对抗 Logits 100% 合规性评测与开销统计（无卡可跑）
PYTHONPATH=. python3 p05_constrained_decoder/bench/schema_compliance_eval.py
PYTHONPATH=. python3 p05_constrained_decoder/bench/overhead_bench.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `schema_compliance_eval.py` 在纯随机扰动 Logits 下生成嵌套 JSON 合法率严格为 **100.0%**。
- [ ] `p05_bitmask_bench` 单步 GPU 位掩码施加耗时远低于 `0.5 ms`（几乎不拖慢 Decode ITL）。
- **挑战**：在 `grammar_fsm.py` 中扩展对 JSON 数组字段（`"items": [...]`）的增量前缀状态支持。
