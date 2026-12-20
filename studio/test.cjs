"use strict";
// Run with Node 20+ against the release pair and compiled reference.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {join} = require("node:path");
const {execFileSync} = require("node:child_process");
const {decoder, tokenizer, complete, randomStream} = require("./engine.js");
const [dir, exe] = process.argv.slice(2);
const weights = fs.readFileSync(join(dir, "model.safetensors"));
const step = decoder(weights.buffer.slice(weights.byteOffset, weights.byteOffset+weights.byteLength));
const changes = fs.readFileSync(join(__dirname, "../runtime/categories.inc"), "utf8")
  .split("\n").slice(1).join("").match(/\d+/g).map(Number);
const codec = tokenizer(fs.readFileSync(join(dir, "bpe.json")), changes);
assert.equal(randomStream(5489)() * 2**32, 3499211612);
function reference(input, ...args) {
  return execFileSync(exe, ["--model", dir, ...args], {input, encoding: "utf8"});
}
for (const s of ["A cat ", "She said, “Hello!”", "e\u0301 🪁猫", "two\n\n3.14", "Once upon a time"]) {
  assert.deepEqual(codec.encode(s), JSON.parse(reference(s,"--tokenize")).ids);
}
for (const [text, temperature] of [["A snail found a boot.", 0], ["The little dragon", .7], ["The moon was ", .8]]) {
  const config = {text, temperature, topP: .9, length: 32, seed: 17};
  const expected = reference(text,"--temperature",String(temperature),"--seed","17","--top-p",".9","--cap","32");
  const actual = [...complete(step, codec, config)].map(x => x.text || "").join("");
  assert.equal(actual, expected);
}
assert.throws(() => [...complete(step, codec, {text: " a".repeat(514)})], /Shorten/);
console.log("MT19937, five tokenizer cases, three native continuations and the context bound passed.");
