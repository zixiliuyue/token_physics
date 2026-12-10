// 云端优先 + 503/超时自动降级到 WebGPU 3B 本地 Worker 客户端
const worker = new Worker("./webgpu_worker.js", { type: "module" });

function runLocalWebGPU(prompt) {
  return new Promise((resolve, reject) => {
    const onMsg = (ev) => {
      worker.removeEventListener("message", onMsg);
      if (ev.data.ok) resolve(ev.data);
      else reject(new Error(ev.data.error));
    };
    worker.addEventListener("message", onMsg);
    worker.postMessage({ type: "infer", prompt });
  });
}

export async function inferWithEdgeFallback(prompt, force503 = false) {
  try {
    if (force503) {
      throw new Error("HTTP_503_SIMULATED");
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    const resp = await fetch("http://127.0.0.1:8000/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "qwen2.5-7b", messages: [{ role: "user", content: prompt }] }),
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (resp.status === 503 || resp.status === 429 || !resp.ok) {
      throw new Error(`HTTP_${resp.status}`);
    }
    const data = await resp.json();
    return { backend: "cloud-gateway", text: data.choices?.[0]?.message?.content ?? JSON.stringify(data) };
  } catch (err) {
    // 捕获云端 503/断网/超时后无缝移交 WebGPU 本地 3B 模型接管
    const edgeRes = await runLocalWebGPU(prompt);
    return { backend: `webgpu-edge (fallback from ${err.message})`, text: edgeRes.text };
  }
}

if (typeof document !== "undefined") {
  document.getElementById("send-btn")?.addEventListener("click", async () => {
    const prompt = document.getElementById("prompt-input").value;
    const force503 = document.getElementById("force-503").checked;
    const badge = document.getElementById("backend-badge");
    const out = document.getElementById("output-box");
    badge.textContent = "推理中...";
    const res = await inferWithEdgeFallback(prompt, force503);
    badge.textContent = res.backend;
    out.textContent = res.text;
  });
}
