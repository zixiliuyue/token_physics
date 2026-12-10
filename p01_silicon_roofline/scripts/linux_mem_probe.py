"""Linux 内核内存层次、NUMA 拓扑、Page Cache 与 PCIe 链路探测脚本。

为什么推理工程师必须懂 Linux 内存层次：
1. Pageable 内存做 H2D 拷贝时，CUDA 驱动必须先复制到临时 Pinned Buffer 再走 DMA，带宽直接腰斩；
2. 多路 CPU/GPU 机器跨 NUMA 节点访问 Pinned RAM 会经过 UPI/xGMI 总线，导致 KV 卸载吞吐暴跌。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List


def read_proc_meminfo() -> Dict[str, int]:
    """读取 /proc/meminfo 关键内存与 HugePages 指标（单位 kB）。"""
    interesting = {"MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal", "HugePages_Total"}
    stats: Dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return stats
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split(":", 1)
        if len(parts) != 2:
            continue
        key = parts[0].strip()
        if key in interesting:
            num_token = parts[1].strip().split()[0]
            stats[key] = int(num_token)
    return stats


def detect_numa_nodes() -> List[str]:
    """扫描 /sys/devices/system/node 下在线 NUMA 节点，评估跨节点 DMA 风险。"""
    node_dir = Path("/sys/devices/system/node")
    if not node_dir.exists():
        return []
    return sorted(p.name for p in node_dir.iterdir() if p.name.startswith("node") and p.name[4:].isdigit())


def detect_pcie_gpu_links() -> List[Dict[str, str]]:
    """从 sysfs 读取 NVIDIA PCIe 显卡设备的当前链路代际与通道宽度（不依赖 nvidia-smi）。"""
    pci_dir = Path("/sys/bus/pci/devices")
    if not pci_dir.exists():
        return []
    gpus: List[Dict[str, str]] = []
    for dev in sorted(pci_dir.iterdir()):
        vendor = dev / "vendor"
        if not vendor.exists():
            continue
        if vendor.read_text(encoding="utf-8").strip().lower() != "0x10de":
            continue
        speed_file = dev / "current_link_speed"
        width_file = dev / "current_link_width"
        gpus.append(
            {
                "pci_slot": dev.name,
                "link_speed": speed_file.read_text(encoding="utf-8").strip() if speed_file.exists() else "unknown",
                "link_width": width_file.read_text(encoding="utf-8").strip() if width_file.exists() else "unknown",
            }
        )
    return gpus


def measure_host_memcpy_gbps(size_mb: int = 32) -> float:
    """测量纯用户态内存块拷贝带宽，作为 Host 端内存子系统基线。"""
    nbytes = size_mb * 1024 * 1024
    src = bytearray(b"a" * nbytes)
    t0 = time.perf_counter()
    dst = bytearray(src)
    dt = max(time.perf_counter() - t0, 1e-9)
    # 防止编译器/解释器优化掉拷贝引用
    if len(dst) != nbytes:
        raise RuntimeError("内存拷贝大小校验失败")
    return (nbytes / dt) / 1e9


def collect_linux_probe() -> Dict[str, Any]:
    """汇总 Linux 内核内存与总线状态。"""
    return {
        "cpu_count": os.cpu_count() or 1,
        "meminfo_kb": read_proc_meminfo(),
        "numa_nodes": detect_numa_nodes(),
        "nvidia_pcie_links": detect_pcie_gpu_links(),
        "host_memcpy_gbps": round(measure_host_memcpy_gbps(16), 2),
    }


if __name__ == "__main__":
    print(json.dumps(collect_linux_probe(), indent=2, ensure_ascii=False))
