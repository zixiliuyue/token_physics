# Stage 11: 边缘推理与端侧服务 (`p11_edge_fallback`)

实现浏览器 WebGPU 3B 量化模型、Apple Silicon MLX / 跨平台 `llama.cpp` 本地回退服务，以及移动端 4GB/6GB 内存约束计算，在云网关返回 `503` 或超时时无缝接管。

```bash
python3 p11_edge_fallback/mobile/mobile_quant_profile.py
```
