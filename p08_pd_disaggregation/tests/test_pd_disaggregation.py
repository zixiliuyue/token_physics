"""Stage 8 P/D 分离、RDMA 通道与 MoE 专家并行单元测试。"""

import unittest

from common.hardware_profiles import get_profile
from common.sim_cluster import VirtualRDMALink
from p08_pd_disaggregation.bench.bench_colocated_vs_pd import run_pd_benchmark
from p08_pd_disaggregation.router.pd_ratio_solver import solve_pd_ratio
from p08_pd_disaggregation.transport.moe_ep_dispatch import model_moe_ep_all_to_all
from p08_pd_disaggregation.transport.rdma_kv_channel import RDMAKVChannel


class TestStage8PDDisaggregation(unittest.TestCase):
    def test_pd_disaggregation_eliminates_itl_spikes(self) -> None:
        res = run_pd_benchmark()
        self.assertLess(res["pd_itl_p99_ms"], res["colocated_itl_p99_ms"])
        self.assertGreaterEqual(res["pd_goodput_rps"], res["colocated_goodput_rps"])

    def test_pd_ratio_solver_and_moe_ep(self) -> None:
        h100 = get_profile("h100_sxm_80g")
        l40s = get_profile("l40s_48g")
        plan = solve_pd_ratio(h100, l40s, avg_prompt_tokens=8192, avg_output_tokens=256, target_rps=5.0)
        self.assertGreaterEqual(plan.prefill_nodes, 1)
        self.assertGreaterEqual(plan.decode_nodes, 1)

        link = VirtualRDMALink("IB_400G", effective_bandwidth_gbps=45.0, base_latency_us=2.0)
        ep = model_moe_ep_all_to_all(batch_tokens=64, hidden_size=4096, top_k=2, ep_size=4, link=link)
        self.assertGreater(ep.all_to_all_bytes_per_layer, 0)

        ch = RDMAKVChannel(link)
        rec = ch.push_kv("req1", 10_000_000, layer_pipelined=True)
        self.assertLess(rec.transfer_ms, 1.0)


if __name__ == "__main__":
    unittest.main()
