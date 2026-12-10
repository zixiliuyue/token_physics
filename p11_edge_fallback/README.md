# Stage 11：边缘推理与端侧服务 (`p11_edge_fallback`)

> **第一性原理**：云端 API 总有返回 503、限流或断网的时刻。把 1.5B~3B 4-bit 量化模型推到浏览器 WebGPU、Apple Silicon MLX 或本地 `llama.cpp`，就能在云故障时守住业务连续性。

---

## 学习目标 & 前置依赖

1. **浏览器内 WebGPU 3B 回退**：前端请求 Stage 10 云网关一旦遇到 `503`/`429`/超时，立即无缝切到本地 `webgpu_worker.js`。
2. **Apple Silicon MLX & `llama.cpp`**：对比统一内存（Unified Memory）带宽利用率与跨平台本地服务回退。
3. **移动端内存安全预算**：量化分析 iOS Jetsam / Android LMK 对 4GB~12GB 手机的严格 RAM 上限。
4. **前置**：Stage 4 量化体积估算、Stage 10 网关 503 信号。

---

## 端云协同 503 自动回退链路

```text
  [浏览器 / 客户端] ──► POST http://127.0.0.1:8000/v1/chat/completions (Stage 10 网关)
         │
         ├── HTTP 200 ──► 直接展示云端/语义缓存输出
         │
         └── HTTP 503 / 超时 (>3s) / 断网
                 ├── 浏览器端: webgpu_worker.js (WebLLM 3B-Q4 本地接管)
                 └── 桌面/服务端: mlx_server.py (macOS) 或 llama_cpp_fallback.py (5060 Ti/CPU)
```

---

## 目录与文件职责

```text
p11_edge_fallback/
├── web_client/
│   ├── index.html                 # 演示页面（带模拟 503 勾选框与后端切换徽章）
│   ├── fallback_client.js         # 超时/503 捕获与自动路由至本地 Worker
│   └── webgpu_worker.js           # 浏览器 WebGPU 推理 Worker 骨架（支持接入 @mlc-ai/web-llm）
├── apple_mlx/
│   ├── mlx_server.py              # 云端 503 回退封装与平台运行时探测（x-inference-backend）
│   ├── metal_memory_bench.py      # M3 Pro/Max、M4 Max 统一内存解码速度估算
│   └── llama_cpp_fallback.py      # 通用 Linux/Windows llama-server HTTP 本地推理适配器
├── mobile/
│   ├── MOBILE_EDGE_GUIDE.md       # iOS CoreML/Metal 与 Android ExecuTorch/MNN 选型矩阵
│   └── mobile_quant_profile.py    # 4GB/6GB/8GB/12GB 手机安全内存预算计算器
└── tests/test_503_fallback.py     # 模拟网关 503 接管、Apple MLX 与移动端内存预算单测
```

---

## 运行方式（前后端真实联调）

```bash
# 1. 终端 A 启动 Stage 10 网关（默认 8000 端口）
PYTHONPATH=. python3 -m p10_semantic_gateway.gateway.main --serve --port 8000

# 2. 终端 B 启动前端静态服务器并用支持 WebGPU 的 Chrome/Edge 打开页面
python3 -m http.server 8081 --directory p11_edge_fallback/web_client

# 3. 测算移动端内存安全预算（无 GPU 可跑）
PYTHONPATH=. python3 p11_edge_fallback/mobile/mobile_quant_profile.py
```

---

## 量化验收标准（DoD）与动手挑战

- [ ] `test_cloud_503_triggers_local_edge_fallback` 验证云端抛 503 后本地端侧接管且返回带 `edge` 标识的响应。
- [ ] `mobile_quant_profile.py` 验证 3B-Q4 模型在 4GB 机型触发超限保护而在 8GB+ 机型安全通过。
- **挑战**：在 5060 Ti 机器拉起 `llama-server -m Qwen2.5-3B-Instruct-Q4_K_M.gguf --port 8080`，结合 `llama_cpp_fallback.py` 跑通真机 503 接管。
