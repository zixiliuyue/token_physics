# Stage 2: Transformer 推理剖析 (`p02_kv_anatomy_calc`)

提供精准的 KV Cache 显存计算器、Prefill/Decode 算术强度分析、长上下文扩展（RoPE/YaRN/Ring Attention）建模，以及针对 **RTX 5060 Ti 16GB** 与 **70B 128K** 部署场景的显存可行性诊断。

```bash
# 计算 Llama-3-70B (80层) 在 128K 上下文下的 KV Cache 占用并检查 5060 Ti 16G 边界
python3 p02_kv_anatomy_calc/cli.py --model llama3_70b --seq-len 131072 --batch 1 --kv-dtype fp16

# 检查 Qwen2.5-7B-INT4 在 RTX 5060 Ti 16GB 上能撑住的最大上下文与并发
python3 p02_kv_anatomy_calc/cli.py --model qwen25_7b --seq-len 32768 --batch 4 --weight-dtype fp4 --kv-dtype fp8 --gpu rtx_5060_ti_16g
```
