// Only initialize the embedded app. emtk's unchanged boot.js owns the canvas,
// WebGPU, DOM event forwarding and frame loop.
(async () => {
  while (!globalThis.emtkReady) {
    if (!navigator.gpu || globalThis.emtkError) {
      URL.revokeObjectURL(config.archive);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  if (config.shared_runtime && globalThis.emtkRuntime) {
    window.addEventListener("pagehide", () => URL.revokeObjectURL(config.archive), { once: true });
  } else { URL.revokeObjectURL(config.archive); }
  try {
    const start = async () => {
      const initialize = globalThis.emtkApp.initialize;
      if ("Suspending" in WebAssembly && typeof initialize.callPromising === "function") {
        await initialize.callPromising();
      } else { initialize(); }
    };
    if (typeof globalThis.emtkInvoke === "function") await globalThis.emtkInvoke(start);
    else await start();
    globalThis.emtkRedraw();
    // Ready means initialization and the resulting frame have completed.
    requestAnimationFrame(() => {
      document.body.classList.add("chimol-ready");
      globalThis.chimolNotebookReady = true;
      document.getElementById("status").textContent = "drawn — Chimol notebook viewer";
    });
  } catch (error) {
    globalThis.emtkError = String((error && error.stack) || error);
    document.getElementById("status").textContent = `failed: ${error}`;
    console.error(error);
  }
})();
