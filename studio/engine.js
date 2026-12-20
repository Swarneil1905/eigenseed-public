"use strict";
// Fixed D65-W layout. The launcher verifies both SHA-256 digests before loading.
const D = 512, F = 1376, EOT = 8191;
const decode = new TextDecoder("utf-8", {fatal: true, ignoreBOM: true});
function tokenizer(bytes, changes) {
  const pieces = Array.from({length: 256}, (_, i) => [i]);
  const ranks = new Map();
  for (const [a, b] of JSON.parse(decode.decode(bytes)).pairs) {
    ranks.set(a * 8192 + b, pieces.length);
    pieces.push(pieces[a].concat(pieces[b]));
  }
  function group(c) {
    let lo = 0, hi = changes.length;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >>> 1;
      if (changes[mid] <= c.codePointAt(0) * 4 + 3) lo = mid;
      else hi = mid;
    }
    return changes[lo] & 3;
  }
  function encode(text) {
    const chars = Array.from(text), ids = [];
    for (let i = 0; i < chars.length;) {
      const begin = i;
      if (chars[i] === " " && i + 1 < chars.length && group(chars[i+1]) !== 3) i++;
      const kind = group(chars[i++]);
      while (i < chars.length && group(chars[i]) === kind) i++;
      const run = Array.from(new TextEncoder().encode(chars.slice(begin, i).join("")));
      while (run.length > 1) {
        let best = EOT, at;
        for (let j = 0; j + 1 < run.length; j++) {
          const id = ranks.get(run[j] * 8192 + run[j+1]);
          if (id < best) { best = id; at = j; }
        }
        if (best === EOT) break;
        run.splice(at, 2, best);
      }
      ids.push(...run);
    }
    return ids;
  }
  // Studio samples complete UTF-8 pieces. The native decoder also supports
  // generating a single Unicode scalar across multiple sampled tokens.
  function visible(piece) {
    try { return decode.decode(new Uint8Array(piece)); }
    catch { return null; }
  }
  const strings = pieces.map(visible);
  function boundary(text, prefix) {
    const last = Array.from(text).at(-1) || " ";
    const word = last === "_" || [1, 2].includes(group(last));
    const stops = word ? '.?!…。！？,:;，：；、—–"”»›)]}」』】' : "\"'”’»›)]}」』】";
    return pieces.map((p, id) => {
      if (prefix && !prefix.every((b, i) => p[i] === b)) return null;
      const s = prefix ? visible(p.slice(prefix.length)) : strings[id];
      if (!s || group(last) === 3) return s;
      const c = String.fromCodePoint(s.codePointAt(0));
      return (group(c) === 3 && !/[\x1c-\x1f]/.test(c)) || stops.includes(c) ? s : null;
    });
  }
  return {pieces, strings, boundary, encode};
}

function linear(w, x) {
  const y = new Float32Array(w.length / x.length);
  for (let i = 0, k = 0; i < y.length; i++) {
    let s = 0;
    for (let j = 0; j < x.length; j += 4, k += 4)
      s += w[k]*x[j] + w[k+1]*x[j+1] + w[k+2]*x[j+2] + w[k+3]*x[j+3];
    y[i] = s;
  }
  return y;
}
function rms(x, gain) {
  let sum = 0;
  for (const v of x) sum += v*v;
  const scale = 1 / Math.sqrt(sum / D + 1e-5);
  return x.map((v, i) => v * scale * gain[i]);
}
function decoder(buffer) {
  const size = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(decode.decode(new Uint8Array(buffer, 8, size)));
  function matrix(name) {
    const [a,b] = header[name + ".weight"].data_offsets;
    return new Float32Array(buffer, 8 + size + a, (b-a)/4);
  }
  const table = matrix("token"), final = matrix("final");
  const layers = Array.from({length: 8}, (_, i) => {
    const tensor = name => matrix("blocks." + i + "." + name);
    return {pre: tensor("pre"), qkv: tensor("qkv"), out: tensor("out"),
      mid: tensor("mid"), gateup: tensor("gateup"), down: tensor("down"),
      keys: new Float32Array(512*D), values: new Float32Array(512*D)};
  });
  // Each request starts at position zero. Only the current prefix is read.
  return function step(id, pos, project) {
    const x = table.slice(id*D, (id+1)*D);
    for (const l of layers) {
      const qkv = linear(l.qkv, rms(x, l.pre));
      for (let j = 0; j < 32; j++) {
        const angle = pos * 10000 ** (-j/32), c = Math.cos(angle), s = Math.sin(angle);
        for (let a = j; a < 2*D; a += 64) {
          const b = a+32, u = qkv[a], v = qkv[b];
          qkv[a] = u*c-v*s;
          qkv[b] = v*c+u*s;
        }
      }
      l.keys.set(qkv.subarray(D, 2*D), pos*D);
      l.values.set(qkv.subarray(2*D), pos*D);
      const att = new Float32Array(D), scores = new Float32Array(pos+1);
      for (let h = 0; h < D; h += 64) {
        let max = -Infinity, sum = 0;
        for (let t = 0; t <= pos; t++) {
          let dot = 0;
          for (let j = h; j < h+64; j++) dot += qkv[j]*l.keys[t*D+j];
          scores[t] = dot/8;
          max = Math.max(max, scores[t]);
        }
        for (let t = 0; t <= pos; t++) sum += scores[t] = Math.exp(scores[t]-max);
        for (let t = 0; t <= pos; t++) {
          const p = scores[t]/sum;
          for (let j = h; j < h+64; j++) att[j] += p*l.values[t*D+j];
        }
      }
      const out = linear(l.out, att);
      for (let i = 0; i < D; i++) x[i] += out[i];
      const gate = linear(l.gateup, rms(x, l.mid));
      for (let i = 0; i < F; i++) gate[i] *= gate[F+i] / (1 + Math.exp(-gate[i]));
      const down = linear(l.down, gate.subarray(0, F));
      for (let i = 0; i < D; i++) x[i] += down[i];
    }
    if (project) return linear(table, rms(x, final));
  };
}

// Same MT19937 initialization and one uniform per sampled step as the C++ runtime.
function randomStream(seed) {
  const a = new Uint32Array(624);
  a[0] = seed;
  for (let i = 1; i < a.length; i++)
    a[i] = Math.imul(1812433253, a[i-1] ^ (a[i-1] >>> 30)) + i;
  let i = 0;
  return () => {
    const y = (a[i] & 0x80000000) | (a[(i+1)%624] & 0x7fffffff);
    let x = a[i] = a[(i+397)%624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    i = (i+1)%624;
    x ^= x >>> 11;
    x ^= (x << 7) & 0x9d2c5680;
    x ^= (x << 15) & 0xefc60000;
    return ((x ^ (x >>> 18)) >>> 0) / 4294967296;
  };
}
function choose(z, allowed, first, config, random) {
  const ids = [];
  for (let i = 0; i < EOT; i++) if (allowed[i] !== null) ids.push(i);
  if (!first) ids.push(EOT);
  ids.sort((a,b) => z[b]-z[a]);
  if (!Number.isFinite(z[ids[0]])) throw Error("Invalid model output.");
  if (!config.temperature) return ids[0];
  let mass = 0;
  const cdf = ids.map(i => mass += Math.exp((z[i]-z[ids[0]])/config.temperature));
  const cut = cdf.find(v => v >= config.topP*mass);
  const u = random()*cut;
  return ids[cdf.findIndex(v => v > u)];
}

function* complete(step, codec, config) {
  const ids = [EOT, ...codec.encode(config.text)];
  const prefix = ids.length > 1 ? codec.pieces[ids.pop()] : null;
  if (ids.length > 512) throw Error("Shorten the opening to fit 512 tokens.");
  let allowed = codec.boundary(config.text, prefix), z;
  for (let i = 0; i < ids.length; i++) {
    z = step(ids[i], i, i === ids.length-1);
    if (!z) yield {prefill: true};
  }
  const random = randomStream(config.seed);
  const limit = Math.min(config.length, 513-ids.length);
  for (let n = 0; n < limit; n++) {
    const id = choose(z, allowed, n === 0 && !!prefix, config, random);
    if (id === EOT) return "End of text";
    const text = allowed[id];
    yield {text, id};
    if (text) allowed = codec.strings;
    else if (n === 0) allowed = codec.boundary(config.text, null);
    if (n+1 < limit) z = step(id, ids.length+n, true);
  }
  return limit < config.length ? "Context limit" : "Token limit";
}

if (typeof module !== "undefined") {
  module.exports = {decoder, tokenizer, complete, randomStream};
} else {
  let step, codec, cancelled;
  self.onmessage = async ({data}) => {
    try {
      if (data.weights) {
        step = decoder(data.weights);
        codec = tokenizer(data.bpe, data.changes);
        postMessage({ready: true});
      } else if (data.stop) {
        cancelled = true;
      } else {
        cancelled = false;
        const run = complete(step, codec, data);
        let count = 0;
        while (!cancelled) {
          const item = run.next();
          if (item.done) return postMessage({done: item.value, count});
          if (!item.value.prefill) postMessage({text: item.value.text, count: ++count});
          await new Promise(resolve => setTimeout(resolve, 0));
        }
        postMessage({done: "Stopped", count});
      }
    } catch (error) {
      postMessage({error: error.message});
    }
  };
}
