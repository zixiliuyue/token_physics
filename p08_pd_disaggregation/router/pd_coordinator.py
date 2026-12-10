"""Prefill / Decode 解耦调度协调器：把计算密集型预填充与内存受限解码拆开执行。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from common.bench_harness import RequestTrace
from p08_pd_disaggregation.transport.rdma_kv_channel import RDMAKVChannel


@dataclass(frozen=True)
class PDIncomingRequest:
    request_id: str
    prompt_tokens: int
    gen_tokens: int
    kv_bytes_per_token: int = 65536


class PDDisaggregatedCoordinator:
    """将请求路由至 Prefill 节点（H100）完成首字，通过 RDMA 交接 KV 后由 Decode 节点（L40）独立生成。"""

    def __init__(self, channel: RDMAKVChannel | None = None) -> None:
        self.channel = channel or RDMAKVChannel()

    def simulate_colocated_vs_disaggregated(
        self,
        requests: List[PDIncomingRequest],
    ) -> dict[str, List[RequestTrace]]:
        """对比同卡混部（长 Prefill 抢占导致 Decode ITL 尖刺）与 P/D 分离的时序表现。"""
        colocated_traces: List[RequestTrace] = []
        pd_traces: List[RequestTrace] = []

        for idx, req in enumerate(requests):
            # 同卡混部：每当有相邻长请求在做 Prefill，正在解码的请求被迫插队卡顿 (+45ms ITL spike)
            has_prefill_interference = (idx % 3 == 1)
            coloc_ttft = 30.0 + req.prompt_tokens * 0.04
            coloc_itls = [
                68.0 if (has_prefill_interference and step == 2) else 22.0
                for step in range(req.gen_tokens)
            ]
            colocated_traces.append(
                RequestTrace(
                    request_id=req.request_id,
                    prompt_tokens=req.prompt_tokens,
                    generated_tokens=req.gen_tokens,
                    ttft_ms=coloc_ttft,
                    itl_ms_list=coloc_itls,
                    total_latency_ms=coloc_ttft + sum(coloc_itls),
                )
            )

            # P/D 分离：H100 专注 Prefill（TTFT 更低），通过 RDMA 传递 KV 后 L40 稳定无干扰 Decode
            receipt = self.channel.push_kv(req.request_id, req.prompt_tokens * req.kv_bytes_per_token)
            pd_ttft = 18.0 + req.prompt_tokens * 0.018 + receipt.transfer_ms
            pd_itls = [19.5 for _ in range(req.gen_tokens)]
            pd_traces.append(
                RequestTrace(
                    request_id=req.request_id,
                    prompt_tokens=req.prompt_tokens,
                    generated_tokens=req.gen_tokens,
                    ttft_ms=pd_ttft,
                    itl_ms_list=pd_itls,
                    total_latency_ms=pd_ttft + sum(pd_itls),
                )
            )

        return {"colocated": colocated_traces, "pd_disaggregated": pd_traces}
