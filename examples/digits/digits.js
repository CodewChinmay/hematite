// Browser glue: shape a drawing like the training data, then call the Blood module.

/** Crop ink (1 = drawn) to its bounds, fit it in 32 x 32, and average 4 x 4 blocks into 64 values. */
export function toPixels(ink, size) {
  let x0 = size, y0 = size, x1 = -1, y1 = -1;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (ink[y * size + x]) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x1 < 0) return null;
  const side = Math.max(y1 - y0 + 1, x1 - x0 + 1), left = (x0 + x1 + 1 - side) / 2, top = (y0 + y1 + 1 - side) / 2;
  const out = new Float64Array(64), n = 128;
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const x = Math.floor(left + (c + 0.5) * side / n), y = Math.floor(top + (r + 0.5) * side / n);
    if (x >= 0 && y >= 0 && x < size && y < size && ink[y * size + x]) out[(r >> 4) * 8 + (c >> 4)] += 1 / 256;
  }
  return out;
}

/** Load digits.wasm and model.csv; returns predict(pixels) -> { digit, odds }. */
export async function load(read) {
  const [wasm, text] = await Promise.all([read("digits.wasm"), read("model.csv")]);
  const { instance: { exports: e } } = await WebAssembly.instantiate(wasm, {});
  e.__wasm_call_ctors?.();
  const model = Float64Array.from(new TextDecoder().decode(text).trim().split(","), Number);
  const room = n => { const p = e.blood_alloc(n * 8, 16) >>> 0; if (!p) throw new Error("out of memory"); return p; };
  const pModel = room(model.length), pImage = room(64), pOut = room(10);
  new Float64Array(e.memory.buffer, pModel, model.length).set(model);
  return pixels => {
    new Float64Array(e.memory.buffer, pImage, 64).set(pixels);
    const digit = e.digits_predict(pModel, model.length, pImage, 64, pOut, 10);
    if (digit < 0) throw new Error("prediction failed");
    return { digit, odds: Array.from(new Float64Array(e.memory.buffer, pOut, 10)) };
  };
}
