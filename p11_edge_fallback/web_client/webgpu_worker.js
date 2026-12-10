// 浏览器 WebGPU 3B 量化模型 Worker（支持 WebLLM 接入；检测无 WebGPU 时明确报错）
let enginePromise = null;

async function ensureEngine() {
  if (!navigator.gpu) {
    throw new Error("当前浏览器不支持 WebGPU（navigator.gpu 不可用）");
  }
  if (!enginePromise) {
    // 生产环境接入 @mlc-ai/web-llm：
    // const { CreateMLCEngine } = await import("https://esm.run/@mlc-ai/web-llm");
    // enginePromise = CreateMLCEngine("Qwen2.5-3B-Instruct-q4f16_1-MLC");
    enginePromise = Promise.resolve({
      model: "Qwen2.5-3B-Instruct-q4f16_1-MLC",
      async generate(prompt) {
        const adapter = await navigator.gpu.requestAdapter();
        const name = adapter?.name || "WebGPU Adapter";
        return `[WebGPU:${name}] (3B-Q4 本地接管) 已接收请求：${prompt}`;
      },
    });
  }
  return enginePromise;
}

self.addEventListener("message", async (ev) => {
  if (ev.data.type !== "infer") return;
  try {
    const eng = await ensureEngine();
    const text = await eng.generate(ev.data.prompt);
    self.postMessage({ ok: true, text });
  } catch (err) {
    self.postMessage({ ok: false, error: err.message });
  }
});
