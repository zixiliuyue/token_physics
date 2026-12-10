"""混沌测试脚本：模拟主云节点连续报错触发熔断并自动降级至备用链与 503 边缘信号。"""

from __future__ import annotations

import json

from p10_semantic_gateway.gateway.main import AIGateway


def run_chaos_suite() -> dict:
    gw = AIGateway()

    # 1. 语义缓存零 GPU 返回测试
    first = gw.handle_chat("Explain PagedAttention memory blocks in LLM serving.")
    second = gw.handle_chat("Explain PagedAttention memory blocks in LLM serving.")

    # 2. 主上游故障注入：连续失败自动降级到备用模型链
    def broken_primary(_p: str) -> str:
        raise RuntimeError("503 primary GPU node down")

    def healthy_backup(p: str) -> str:
        return f"[backup-8b] {p}"

    degraded = gw.handle_chat(
        "New uncached query during primary outage",
        upstreams=[("primary-cloud", broken_primary), ("fallback-backup", healthy_backup)],
    )

    # 3. 全部云上游不可用 -> 输出 503 信号交由 Stage 11 客户端边缘接管
    total_outage = gw.handle_chat(
        "Uncached query when all cloud nodes down",
        upstreams=[("primary-cloud", broken_primary), ("fallback-backup", broken_primary)],
    )

    return {
        "first_gpu_touched": first.gpu_touched,
        "second_cache_backend": second.backend_used,
        "second_gpu_touched": second.gpu_touched,
        "degraded_backend": degraded.backend_used,
        "total_outage_status": total_outage.status_code,
    }


if __name__ == "__main__":
    print(json.dumps(run_chaos_suite(), indent=2, ensure_ascii=False))
