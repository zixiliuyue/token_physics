"""冷启动缓解器：对比冷拉镜像 vs NVMe 预热权重缓存 vs 内存快照的启动耗时。"""

from __future__ import annotations


def estimate_cold_start_seconds(
    model_size_gb: float,
    source: str = "nvme_local_cache",
) -> float:
    """估算不同权重存放位置下的实例就绪冷启动秒数（含容器与引擎初始化固定开销）。"""
    bw_gbps_map = {
        "remote_s3_cold": 0.8,      # 公网/对象存储拉取
        "nvme_local_cache": 5.5,    # 本地 NVMe Raid/Host 缓存加载
        "pinned_ram_snapshot": 18.0,  # 宿主机内存预热快照（H2D）
    }
    if source not in bw_gbps_map:
        raise ValueError(f"未知权重源: {source}")
    engine_init_s = 6.0
    return round(engine_init_s + model_size_gb / bw_gbps_map[source], 2)
