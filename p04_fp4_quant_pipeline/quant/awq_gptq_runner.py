"""AWQ / GPTQ / FP8 校准执行封装（未安装 AutoAWQ/vLLM 时安全提示）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuantRecipe:
    method: str  # "fp4" | "fp8" | "int8_smoothquant" | "awq_int4" | "gptq_int4"
    bits: int
    group_size: int
    vllm_quantization_flag: str


QUANT_RECIPES = {
    "fp8": QuantRecipe("fp8", 8, 0, "fp8"),
    "int8_smoothquant": QuantRecipe("int8_smoothquant", 8, 0, "compressed-tensors"),
    "awq_int4": QuantRecipe("awq_int4", 4, 128, "awq"),
    "gptq_int4": QuantRecipe("gptq_int4", 4, 128, "gptq"),
    "fp4": QuantRecipe("fp4", 4, 16, "fp4"),
}


def build_vllm_launch_args(model_path: str, recipe_key: str) -> list[str]:
    """生成可直接用于 vLLM 基准测试的标准启动参数。"""
    r = QUANT_RECIPES[recipe_key]
    return ["vllm", "serve", model_path, "--quantization", r.vllm_quantization_flag]
