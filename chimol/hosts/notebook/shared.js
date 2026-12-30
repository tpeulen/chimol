// Share the interpreter and GPU backend in the owning page. Each output still
// mounts emtk's normal WebPage, with separate engine imports and input paths.
(() => {
  const embedded = JSON.parse(document.getElementById("emtk-config").textContent);
  if (!embedded.shared_runtime || window.parent === window) return;
  let owner;
  try {
    owner = window.parent;
    if (!owner.document) return;
  } catch (_) { return; } // Sandboxed/cross-origin hosts keep independent boot.

  const storeKey = "__chimolNotebookRuntimes";
  const runtimes = owner[storeKey] || (owner[storeKey] = new owner.Map());
  const key = `${embedded.pyodide_url}|${embedded.runtime_key}`;

  function createPool() {
    const pool = { key, clients: new owner.Set(), starts: 0, serial: 0,
                   running: false, leases: 0, queue: [], active: null };
    pool.busy = () => pool.running || pool.leases > 0;
    const drain = () => {
      if (pool.busy() || !pool.queue.length) return;
      const job = pool.queue.shift();
      pool.running = true;
      Promise.resolve().then(job.task).then(job.resolve, job.reject).finally(() => {
        pool.running = false;
        drain();
      });
    };
    pool.enqueue = (task) => new owner.Promise((resolve, reject) => {
      pool.queue.push({ task, resolve, reject });
      drain();
    });
    pool.call = (task) => {
      if (pool.busy()) {
        pool.enqueue(task).catch((error) => console.error(error));
        return undefined;
      }
      pool.running = true;
      try { return task(); }
      finally { pool.running = false; drain(); }
    };
    pool.remove = (path) => {
      const fs = pool.pyodide.FS;
      if (!fs.analyzePath(path).exists) return;
      const node = fs.lookupPath(path, { follow_mount: false }).node;
      // Never recursively remove a mounted user's directory.
      if (node.mounted) fs.unmount(path);
      const stat = fs.lstat(path);
      if (fs.isDir(stat.mode)) {
        for (const name of fs.readdir(path)) if (name !== "." && name !== "..") pool.remove(`${path}/${name}`);
        fs.rmdir(path);
      } else { fs.unlink(path); }
    };
    const windowMethods = new owner.Set(["fetch", "setTimeout", "clearTimeout", "setInterval",
      "clearInterval", "requestAnimationFrame", "cancelAnimationFrame", "queueMicrotask",
      "atob", "btoa", "getComputedStyle", "addEventListener", "removeEventListener"]);
    const globals = new owner.Proxy(owner, {
      get(target, name) {
        if (name === "globalThis" || name === "window" || name === "self") return globals;
        const current = pool.active && pool.active.window;
        if (current && (name === "document" || name === "location" || String(name).startsWith("emtk"))) {
          return current[name];
        }
        const value = Reflect.get(target, name, target);
        return windowMethods.has(name) && typeof value === "function" ? value.bind(target) : value;
      },
    });
    pool.load = (config, report) => {
      if (!pool.ready) {
        pool.ready = (async () => {
          report("loading shared Pyodide…");
          const factory = await new owner.Promise((resolve, reject) => {
            const script = owner.document.createElement("script");
            script.src = config.pyodide_url;
            script.onload = () => resolve(owner.loadPyodide);
            script.onerror = () => { script.remove(); reject(new Error("Could not load Pyodide")); };
            owner.document.head.appendChild(script);
          });
          const py = await factory({ enableRunUntilComplete: true, jsglobals: globals });
          pool.starts += 1;
          pool.pyodide = py;
          report("loading numpy, Pillow…");
          await py.loadPackage(config.pyodide_packages);
          const response = await owner.fetch(config.archive);
          if (!response.ok) throw new Error(`archive: ${response.status}`);
          const base = `/chimol_runtime_${config.runtime_key}`;
          pool.base = base;
          py.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: base });
          pool.remove(`${base}/chimol/hosts/notebook/files`);
          pool.remove(`${base}/chimol/hosts/notebook/startup.json`);
          py.globals.set("_chimol_runtime_root", base);
          py.runPython("import sys; sys.path.insert(0, _chimol_runtime_root)");
          report("requesting a shared GPU device…");
          await py.runPythonAsync(`
from emtk.gpu import api, browser
api.use_backend(browser)
_chimol_adapter = await browser.request_adapter_async()
await _chimol_adapter.request_device_async()
from chimol.hosts.notebook.runtime import mount_shared
`);
          pool.mount = py.globals.get("mount_shared");
          return py;
        })().catch((error) => {
          if (runtimes.get(key) === pool) runtimes.delete(key);
          throw error;
        });
      } else {
        report("reusing notebook Python runtime…");
      }
      return pool.ready;
    };
    return pool;
  }

  globalThis.emtkRuntime = async (config, canvas, report) => {
    let pool = runtimes.get(key);
    if (!pool) { pool = createPool(); runtimes.set(key, pool); }
    const py = await pool.load(config, report);
    const client = { window, disposed: false, page: null };
    pool.clients.add(client);
    const root = `${pool.base}/views/${++pool.serial}`;
    config.extract_dir = root;
    document.getElementById("emtk-config").textContent = JSON.stringify(config);
    const enter = () => { pool.leases += 1; pool.active = client; };
    const leave = () => {
      pool.leases -= 1;
      pool.active = null;
      owner.queueMicrotask(() => { if (!pool.busy() && pool.queue.length) pool.call(() => {}); });
    };
    const runtime = {
      pyodide: py,
      busy: pool.busy,
      call: pool.call,
      promising: pool.enqueue,
      mountDirectory(handle, at) {
        // File-system handles belong to the realm that created them. Clone
        // into the notebook owner so closing an output cannot invalidate sync.
        const persistent = owner.structuredClone(handle);
        return pool.enqueue(() => py.mountNativeFS(at, persistent));
      },
      async mount(target, spec) {
        return pool.enqueue(async () => {
          try {
            if (client.disposed) throw new Error("Viewer was removed before startup");
            report("starting viewer…");
            const response = await owner.fetch(config.archive);
            if (!response.ok) throw new Error(`archive: ${response.status}`);
            if (client.disposed) throw new Error("Viewer was removed before startup");
            py.unpackArchive(await response.arrayBuffer(), "zip", { extractDir: root });
            const page = pool.mount(target, root, spec, enter, leave);
            client.page = page;
            return page;
          } catch (error) {
            client.disposed = true;
            pool.clients.delete(client);
            client.window = null;
            pool.remove(root);
            throw error;
          }
        });
      },
      close(page) {
        if (client.closing) return client.closing;
        client.disposed = true;
        client.closing = pool.enqueue(async () => {
          try {
            const mounted = client.window.emtkMount;
            if (mounted) await mounted.syncfs();
          }
          finally {
            try { page.close(); }
            finally {
              page.destroy();
              const app = client.window.emtkApp;
              if (app && typeof app.destroy === "function") app.destroy();
              pool.clients.delete(client);
              client.page = null;
              client.window = null;
              pool.remove(root);
            }
          }
        });
        return client.closing;
      },
    };
    window.addEventListener("pagehide", () => {
      client.disposed = true;
      if (client.page) runtime.close(client.page).catch((error) => console.error(error));
      else { pool.clients.delete(client); client.window = null; }
    }, { once: true });
    globalThis.chimolSharedRuntime = pool;
    return runtime;
  };
})();
