# 移动端端侧推理架构选型与约束指南

| 平台 | 推荐后端 | 量化格式 | 关键物理约束 |
| :--- | :--- | :--- | :--- |
| **iOS (iPhone 15/16 Pro+)** | CoreML / MLX Swift / Metal | 4-bit / Palettized 4-bit | Jetsam 严格限制单 App 常驻内存（8GB 机型建议模型+KV $\le 3.3\text{ GB}$） |
| **Android (骁龙 8 Gen 3/Elite)** | ExecuTorch (QNN/Vulkan) · MNN · llama.cpp | Q4_0 / Q4_K_M / INT4 | 持续推理 3 分钟后易触发温控降频（Thermal Throttling），需控制 Prefill 分块与线程绑核 |
