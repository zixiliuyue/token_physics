"""单机双端点 Socket/TCP KV 传输仿真器：模拟真实跨节点 RDMA 字节流与背景拥塞抖动。"""

from __future__ import annotations

import random
import socket
import threading
import time
from dataclasses import dataclass

from common.sim_cluster import VirtualRDMALink


@dataclass(frozen=True)
class MockRDMAStats:
    bytes_transferred: int
    wall_ms: float
    effective_gbps: float


def run_loopback_kv_transfer(payload_bytes: int = 1024 * 1024, jitter_seed: int = 42) -> MockRDMAStats:
    """在本地环回网卡真实传输 KV 字节块并叠加受控抖动模型。"""
    rng = random.Random(jitter_seed)
    data = b"\xab" * payload_bytes
    received = bytearray()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _receiver() -> None:
        conn, _ = srv.accept()
        with conn:
            while len(received) < payload_bytes:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                received.extend(chunk)
        srv.close()

    th = threading.Thread(target=_receiver, daemon=True)
    th.start()

    t0 = time.perf_counter()
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as cli:
        cli.sendall(data)
    th.join(timeout=5.0)
    raw_ms = (time.perf_counter() - t0) * 1000.0

    # 结合 400G IB 理论时延与随机背景流量抖动
    ib_link = VirtualRDMALink("IB_400G_JITTER", effective_bandwidth_gbps=45.0, base_latency_us=4.0)
    model_ms = ib_link.transfer_time_ms(payload_bytes) * rng.uniform(0.95, 1.15)
    wall_ms = max(raw_ms, model_ms)
    eff_gbps = (payload_bytes / (wall_ms * 1e-3)) / 1e9
    return MockRDMAStats(len(received), round(wall_ms, 3), round(eff_gbps, 2))
