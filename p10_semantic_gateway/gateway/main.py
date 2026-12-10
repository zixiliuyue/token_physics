"""AI 网关核心调度管道、可观测性中间件与零依赖 HTTP OpenAI 兼容服务端。

支持直接启动供 Stage 11 WebGPU 客户端联调：
  python3 -m p10_semantic_gateway.gateway.main --serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, List

from p10_semantic_gateway.gateway.reliability import CircuitBreaker, TokenBucketRateLimiter
from p10_semantic_gateway.gateway.semantic_cache import SemanticCache
from p10_semantic_gateway.gateway.smart_router import SmartRouter
from p10_semantic_gateway.gateway.telemetry_middleware import GatewayTelemetry


@dataclass(frozen=True)
class GatewayResponse:
    text: str
    backend_used: str  # "semantic-cache" | "primary-cloud" | "fallback-backup" | "edge-503-signal"
    status_code: int
    cache_similarity: float = 0.0
    gpu_touched: bool = True


class AIGateway:
    """整合语义缓存（零 GPU 命中）、智能路由、限流熔断与多级回退链的网关核心。"""

    def __init__(
        self,
        cache: SemanticCache | None = None,
        router: SmartRouter | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
    ) -> None:
        self.cache = cache or SemanticCache(similarity_threshold=0.98)
        self.router = router or SmartRouter()
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter(rate_per_sec=100.0, capacity=100.0)
        self.breakers: Dict[str, CircuitBreaker] = {
            "primary-cloud": CircuitBreaker(failure_threshold=2),
            "fallback-backup": CircuitBreaker(failure_threshold=2),
        }
        self.telemetry = GatewayTelemetry()
        self.gpu_invocation_count: int = 0

    def handle_chat(
        self,
        prompt: str,
        model: str = "qwen2.5-7b",
        system_prompt: str = "",
        session_id: str = "default",
        temperature: float = 0.0,
        upstreams: List[tuple[str, Callable[[str], str]]] | None = None,
    ) -> GatewayResponse:
        t0 = time.perf_counter()
        if not self.rate_limiter.allow():
            resp = GatewayResponse("Rate limit exceeded", "rate-limiter", status_code=429, gpu_touched=False)
            self.telemetry.record(resp.backend_used, resp.status_code, (time.perf_counter() - t0) * 1000.0)
            return resp

        if self.telemetry.chaos_force_503:
            resp = GatewayResponse("Chaos 503 injected; trigger edge fallback", "edge-503-signal", status_code=503, gpu_touched=False)
            self.telemetry.record(resp.backend_used, resp.status_code, (time.perf_counter() - t0) * 1000.0)
            return resp

        # 1. 先查 >0.98 语义缓存，命中则完全不触及 GPU
        cached = self.cache.lookup(prompt, model=model, system_prompt=system_prompt, temperature=temperature)
        if cached is not None:
            resp_text, sim = cached
            resp = GatewayResponse(resp_text, "semantic-cache", status_code=200, cache_similarity=sim, gpu_touched=False)
            self.telemetry.record(resp.backend_used, resp.status_code, (time.perf_counter() - t0) * 1000.0)
            return resp

        # 2. 计算路由决策并按熔断器状态遍历回退链
        decision = self.router.route(prompt, session_id=session_id)
        chain = upstreams or [
            ("primary-cloud", lambda p: f"[{decision.target_tier}@{decision.backend_worker}] {p}"),
        ]

        for name, fn in chain:
            br = self.breakers.setdefault(name, CircuitBreaker())
            if br.is_open():
                continue
            try:
                self.gpu_invocation_count += 1
                out = fn(prompt)
                br.record_success()
                if not self.cache.should_bypass(prompt, temperature):
                    self.cache.put(prompt, out, model=model, system_prompt=system_prompt)
                resp = GatewayResponse(out, name, status_code=200, gpu_touched=True)
                self.telemetry.record(resp.backend_used, resp.status_code, (time.perf_counter() - t0) * 1000.0)
                return resp
            except RuntimeError:
                br.record_failure()
                continue

        # 所有云端上游熔断或宕机，返回 503 触发 Stage 11 端侧 WebGPU/MLX 降级回退
        resp = GatewayResponse("Upstream unavailable; trigger edge fallback", "edge-503-signal", status_code=503, gpu_touched=False)
        self.telemetry.record(resp.backend_used, resp.status_code, (time.perf_counter() - t0) * 1000.0)
        return resp


def create_http_server(host: str = "127.0.0.1", port: int = 8000, gateway: AIGateway | None = None) -> ThreadingHTTPServer:
    """构建零外部依赖的 OpenAI 兼容 HTTP 网关，供 Stage 11 WebGPU 客户端与 Stage 12 压测联调。"""
    gw = gateway or AIGateway()

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict, extra_headers: dict | None = None) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json(204, {})

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/metrics":
                self._send_json(200, gw.telemetry.snapshot())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))

            if self.path == "/chaos/toggle-503":
                gw.telemetry.chaos_force_503 = bool(data.get("enabled", not gw.telemetry.chaos_force_503))
                self._send_json(200, {"chaos_force_503": gw.telemetry.chaos_force_503})
                return

            if self.path == "/v1/chat/completions":
                msgs = data.get("messages") or []
                prompt = msgs[-1].get("content", "") if msgs else data.get("prompt", "")
                res = gw.handle_chat(
                    prompt=prompt,
                    model=data.get("model", "qwen2.5-7b"),
                    temperature=float(data.get("temperature", 0.0)),
                )
                self._send_json(
                    res.status_code,
                    {
                        "id": "chatcmpl-token-physics",
                        "model": data.get("model", "qwen2.5-7b"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": res.text}}],
                        "token_physics": {
                            "backend_used": res.backend_used,
                            "gpu_touched": res.gpu_touched,
                            "cache_similarity": res.cache_similarity,
                        },
                    },
                    extra_headers={"x-inference-backend": res.backend_used},
                )
                return

            self._send_json(404, {"error": "unknown endpoint"})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TokenPhysics Semantic AI Gateway")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.serve:
        srv = create_http_server(args.host, args.port)
        print(f"[AI Gateway] 监听 http://{args.host}:{args.port} (/v1/chat/completions, /metrics, /chaos/toggle-503)")
        srv.serve_forever()
