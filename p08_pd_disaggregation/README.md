# Stage 8: 分布式与解耦推理 (`p08_pd_disaggregation`)

实现 Prefill/Decode 资源池解耦路由、P:D 比例求解器、基于虚拟 RDMA/IB 链路的 KV 传递通道、MoE 专家并行（EP）All-to-All 通信建模，以及混部 vs P/D 分离尾延迟对比实验。

```bash
python3 p08_pd_disaggregation/bench/bench_colocated_vs_pd.py
```
