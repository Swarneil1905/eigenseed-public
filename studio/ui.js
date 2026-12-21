"use strict";
const $ = id => document.getElementById(id);
const opening = $("opening"), output = $("text");
const hosted = typeof startWeb === "function";
let pending;
const starters = [
  "Once upon a time, there was a little dragon who was afraid of fire.",
  "A snail found a boot.",
  "When Lily opened the little blue door, she saw",
  "Every morning, a small bird left a gift on Ben's window."
];
let worker, running = false, ready = false, start, index = 0;
function notice(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}
function refresh() {
  $("count").textContent = Array.from(opening.value).length + " characters";
  $("generate").disabled = (!ready && !hosted) || running || !opening.value.trim();
  $("clear").disabled = running || !(opening.value || output.textContent);
  $("starter").disabled = running || !!opening.value;
  $("starter").querySelector("span").textContent = opening.value ? "Clear to try a starter" : "Try a story opening";
  $("copy").disabled = running || !output.textContent;
  output.hidden = !output.textContent;
  $("empty").hidden = !output.hidden;
}
function busy(active) {
  running = active;
  opening.readOnly = $("controls").disabled = $("reset").disabled = active;
  $("generate").hidden = active;
  $("stop").hidden = !active;
  $("stop").disabled = false;
  document.body.classList.toggle("busy", active);
  $("hint").textContent = active ? "Reading your opening…" : "Your continuation will appear here.";
  refresh();
}
function clearResult() {
  output.textContent = "";
  $("time").textContent = "— s";
  $("speed").textContent = "— tok/s";
  $("reason").textContent = "";
  notice();
  refresh();
}
opening.oninput = clearResult;
$("clear").onclick = () => { opening.value = ""; clearResult(); opening.focus(); };
$("starter").onclick = () => {
  opening.value = starters[index++ % starters.length];
  clearResult();
  opening.focus();
};
if (/Mac/.test(navigator.platform)) $("shortcut").textContent = "⌘ + Enter";
opening.onkeydown = e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    $("generate").click();
  }
};
for (const row of document.querySelectorAll(".control")) {
  const [field, slider] = row.querySelectorAll("input");
  slider.oninput = () => { field.value = slider.value; };
  field.oninput = () => { if (field.validity.valid) slider.value = field.value; };
}
$("reset").onclick = () => {
  for (const el of document.querySelectorAll("input")) el.value = el.defaultValue;
};
$("random").onclick = () => { $("seed").value = crypto.getRandomValues(new Uint32Array(1))[0]; };
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(output.textContent);
    $("copy").querySelector("span").textContent = "Copied";
    setTimeout(() => { $("copy").querySelector("span").textContent = "Copy"; }, 1400);
  } catch { notice("Select the continuation and copy it with your keyboard."); }
};
$("details").onclick = $("help").onclick = () => $("guide").showModal();
$("close").onclick = () => $("guide").close();
$("generate").onclick = () => {
  if ((!ready && !hosted) || running || !opening.value.trim()) return;
  const request = {text: opening.value};
  for (const id of ["temperature", "topP", "length", "seed"]) {
    if (!$(id).reportValidity()) return;
    request[id] = $(id).valueAsNumber;
  }
  clearResult();
  busy(true);
  if (!ready) {
    pending = request;
    startWeb();
  } else {
    generate(request);
  }
};
function generate(request) {
  start = performance.now();
  $("hint").textContent = "Reading your opening…";
  worker.postMessage(request);
}
$("stop").onclick = () => {
  $("stop").disabled = true;
  if (hosted && controller) controller.abort();
  else if (worker) worker.postMessage({stop: true});
};
function receive({data}) {
  if (data.ready) {
    ready = true;
    $("status").textContent = "Verified locally";
    $("status").className = "ready";
    if (hosted) {
      $("progress").hidden = true;
      $("downloadNote").textContent = "Your text stays in this browser.";
      if (pending) generate(pending);
      pending = null;
    }
    refresh();
  } else if (data.error) {
    if (!ready) return failed();
    busy(false);
    notice(data.error);
  } else if (data.done) {
    const elapsed = (performance.now()-start)/1000;
    busy(false);
    $("time").textContent = elapsed.toFixed(2) + " s";
    $("speed").textContent = (data.count/elapsed).toFixed(1) + " tok/s";
    $("reason").textContent = data.done;
    if (!output.textContent) $("hint").textContent = "No visible continuation. Try a different seed or a longer limit.";
  } else {
    output.textContent += data.text;
    refresh();
  }
}
function failed(cancelled = false) {
  if (worker) worker.terminate();
  pending = null;
  ready = false;
  busy(false);
  $("status").textContent = "Unavailable";
  $("status").className = "";
  if (hosted) {
    $("progress").hidden = true;
    $("status").textContent = cancelled === true ? "Loading stopped" : "Try again";
    if (cancelled !== true) notice("Could not load or verify the model. Check your connection and press Generate again, or use the offline ZIP.");
    return;
  }
  notice("Could not start the model. Extract the complete Story Studio ZIP and open Story Studio.html in a current desktop browser.");
}
async function unpack(name, size, expected) {
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const node of document.getElementsByName(name)) {
    const chunk = atob(node.textContent);
    node.textContent = "";
    for (let j = 0; j < chunk.length; j++) bytes[offset++] = chunk.charCodeAt(j);
  }
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hex = Array.from(digest, b => b.toString(16).padStart(2,"0")).join("");
  if (hex !== expected || offset !== size) throw Error("Checksum mismatch");
  return bytes.buffer;
}
async function load() {
  const weights = await unpack("weights", 118004200, "b9017019917b60ab7d1e2c3040a640929759f52b865553aad9dea34e0ee93e09");
  const bpe = await unpack("bpe", 83993, "f90cae1053074e6e9cbffff4a289191c4f6e1dfe73518cc8afd13cd3d275c4a2");
  initWorker(weights, bpe);
}
function initWorker(weights, bpe) {
  const url = URL.createObjectURL(new Blob([$("engine").textContent], {type: "text/javascript"}));
  worker = new Worker(url);
  URL.revokeObjectURL(url);
  worker.onerror = failed;
  worker.onmessage = receive;
  worker.postMessage({weights, bpe, changes: [/*UNICODE_TABLE*/]}, [weights,bpe]);
}
refresh();
if (hosted) {
  $("explain").onclick = () => { $("learn").open = true; };
} else {
  load().catch(failed);
}
