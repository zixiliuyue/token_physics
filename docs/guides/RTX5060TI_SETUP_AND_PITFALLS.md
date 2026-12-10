# RTX 5060 Ti 16GB (`sm_120`) 实机部署与避坑指南

> 面向 **Win10/11 + WSL2 Ubuntu 24.04 + RTX 5060 Ti 16GB (`Blackwell sm_120`)** 开发环境，汇总编译、Nsight Compute、16GB 显存规划及无卡 CI 降级边界。

---

## 一、环境检查与编译策略

### 1. CUDA 版本与架构标志（`CMakeLists.txt` 已自动适配）
- **CUDA 12.8+ / 13.x（推荐 5060 Ti 宿主机环境）**：原生支持 `sm_120`，`CMakeLists.txt` 会启用 `-gencode arch=compute_120,code=sm_120`。
- **CUDA 12.0 ~ 12.7（如旧容器或 CI 机）**：仅编译到 `sm_90`（`compute_90`），在 5060 Ti 上通过驱动 **PTX JIT** 仍可运行，但建议生产环境升级至 CUDA 12.8+ 与 PyTorch `cu128+`。

### 2. 一键环境体检
```bash
python3 scripts/check_env.py
```
检查输出中的 `gpu_telemetry.simulated_gpu` 是否为 `false`，以及 `compiled_cuda_shared_libs` 是否全部为 `true`。

---

## 二、6 个高频踩坑与解决方案

| 现象 | 根因 | 解决方案 |
| :--- | :--- | :--- |
| **1. WSL2 下 `wsl` 突然内存 OOM 崩溃** | 加载 7B/14B 模型权重时超出默认 WSL2 50% 宿主内存限制 | 在 `C:\Users\<用户名>\.wslconfig` 显式配置足够 `memory` 与 `swap=16GB`，执行 `wsl --shutdown` 重启 |
| **2. WSL2 里运行 `nvidia-smi` 报错或找不到驱动** | 在 WSL2 Ubuntu 内错误执行了 `apt install nvidia-driver-*` 覆盖了宿主映射 | 绝对不要在 WSL2 内安装 Linux NVIDIA 显卡驱动，仅安装 `cuda-toolkit`；驱动由 Windows 宿主统一映射 |
| **3. `ncu` 报 `ERR_NVGPUCTRPERM` 无权限采集计数器** | 普通用户未打开 GPU 硬件性能计数器访问权限 | 在 Windows NVIDIA 控制面板 → 开发者 → 允许所有用户访问 GPU 性能计数器 |
| **4. 跑 70B 128K 示例直接显存爆炸** | 70B FP16 权重 ~141 GB + 128K KV 40 GiB 远超 16GB 显存 | 5060 Ti 16GB 用于 **70B 数学/仿真验证**，真实上卡加载请切换仓库内预设的 `qwen25_3b`（~1.8GB FP4）或 `qwen25_7b`（~4.2GB FP4） |
| **5. `python3 scripts/xxx.py` 报 `ModuleNotFoundError: No module named 'common'`** | 直接运行子目录脚本时 Python 默认只把脚本所在目录加入 `sys.path` | 使用仓库根目录下的 `PYTHONPATH=. python3 ...` 或直接运行已内置 `_ROOT` 注入的 `scripts/check_env.py`、`scripts/generate_portal.py` |
| **6. 阶段 8/9 无多节点 H100/IB 网卡和 K8s 集群** | 本地只有单张 5060 Ti 开发机 | 所有分布式与调度模块均内置仿真闭环（`mock_rdma_sim.py`、`spot_drain_controller.py`），输出显式标注 `[SIMULATED]` |

---

## 三、RTX 5060 Ti 16GB 显存推荐预算线

- **系统/WDDM/桌面占用**：若显示器接在独立显卡上会吃掉 `1.0 ~ 1.5 GB`（建议主屏插核显释放完整 16GB）。
- **单卡甜点模型**：
  - **Qwen2.5-3B (INT4/FP4)**：权重 ~1.8 GB，可跑 `32K` 上下文 + 投机解码草稿模型。
  - **Qwen2.5-7B (FP4/AWQ)**：权重 ~4.3 GB，留出 `> 10 GB` KV Cache 空间，可流畅实测连续批处理、xgrammar 与 vLLM/SGLang 帕累托对比。
