// Only the hosted build includes this loader. Fetch public assets on demand.
// No opening or generated text is ever used to construct a request.
const modelBase = "https://huggingface.co/Swarneil19/Eigenseed-Story-30M/resolve/5ba4b28533ac2c3a62feec3e289051e00fe8e7d7/";
const cacheName = "eigenseed-story-d65w-v1";
let controller;
function progress(message, fraction) {
  $("status").textContent = message;
  $("status").className = "working";
  $("hint").textContent = message;
  $("progress").hidden = false;
  $("progress").value = fraction;
}
async function file(name, size, expected, signal) {
  const url = modelBase + name;
  let cache;
  try { cache = await caches.open(cacheName); } catch { /* Restricted storage */ }
  if (cache) {
    try {
      const saved = await cache.match(url);
      if (saved) {
        const bytes = await saved.arrayBuffer();
        if (bytes.byteLength === size && await valid(bytes, expected)) return bytes;
        await cache.delete(url);
      }
    } catch { /* A browser may evict cached bytes at any time. */ }
  }
  const res = await fetch(url, {credentials: "omit", referrerPolicy: "no-referrer",
                                cache: "no-store", signal});
  if (!res.ok || !res.body) throw Error("Download failed");
  const reader = res.body.getReader();
  const buffer = new Uint8Array(size);
  let offset = 0, previous = -1;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    if (offset + value.length > size) {
      await reader.cancel();
      throw Error("Unexpected file size");
    }
    buffer.set(value, offset);
    offset += value.length;
    const percent = Math.floor(offset * 100 / size);
    if (size > 100000 && previous !== percent) {
      progress("Loading model · " + percent + "%", offset / size);
      previous = percent;
    }
  }
  progress("Checking model files…", 1);
  if (offset !== size || !await valid(buffer, expected)) throw Error("File verification failed");
  if (cache) {
    try { await cache.put(url, new Response(buffer)); } catch { /* Cache is optional */ }
  }
  return buffer.buffer;
}
async function valid(bytes, expected) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(hash, x => x.toString(16).padStart(2,"0")).join("") === expected;
}
async function startWeb() {
  controller = new AbortController();
  const signal = controller.signal;
  const timeout = setTimeout(() => controller.abort(), 240000);
  try {
    progress("Checking browser cache…", 0);
    const bpe = await file("bpe.json", 83993, "__TOKENIZER__", signal);
    const weights = await file("model.safetensors", 118004200, "__WEIGHTS__", signal);
    if (signal.aborted) throw Error("Cancelled");
    initWorker(weights, bpe);
  } catch {
    failed(signal.aborted && $("stop").disabled);
  } finally {
    clearTimeout(timeout);
    controller = null;
  }
}
