// SignSense: same preprocessing as features.py and the same five 1D-CNN models
const WORDS = ["hello","thankyou","please","yes","no","wait","finish","where","go","home","drink","book","airplane","car","jump"];

function preprocess(frames) {            // 30 frames of 144 values, NaN = missing
  const out = frames.map(f => {
    const a = 42 * 3, b = 43 * 3;
    let w = Math.hypot(f[a] - f[b], f[a+1] - f[b+1]); if (!(w > 1e-6)) w = NaN;
    return Float32Array.from(f, (v, i) => (v - (f[a + i%3] + f[b + i%3]) / 2) / w);
  });
  for (const s of [0, 63]) {             // fill gaps of up to 5 frames per hand
    const seen = out.flatMap((f, t) => f.slice(s, s+63).every(Number.isNaN) ? [] : [t]);
    for (let k = 1; k < seen.length; k++) {
      const p = seen[k-1], q = seen[k], gap = q - p - 1;
      if (gap < 1 || gap > 5) continue;
      for (let j = 1; j <= gap; j++) for (let i = s; i < s+63; i++)
        out[p+j][i] = out[p][i] * (1 - j/(gap+1)) + out[q][i] * j/(gap+1);
    }
  }
  const x = new Float32Array(30 * 144);
  out.forEach((f, t) => f.forEach((v, i) => x[t*144+i] = Number.isNaN(v) ? 0 : v));
  return x;
}

function loadModels(buffer) {
  const all = new Float32Array(buffer); let at = 0;
  const take = n => all.subarray(at, at += n);
  const conv = (k, i, o) => ({k, i, o, W: take(k*i*o), b: take(o), g: take(o), be: take(o), m: take(o), v: take(o)});
  const dense = (i, o) => ({i, o, W: take(i*o), b: take(o)});
  return Array.from({length: 5}, () => ({
    c: [conv(5,144,64), conv(5,64,64), conv(3,64,128), conv(3,128,128), conv(3,128,256)],
    d1: dense(512,128), d2: dense(128,15)
  }));
}

function conv1d(x, n, c) {               // convolution, batch norm, ReLU
  const y = new Float32Array(n * c.o), pad = (c.k - 1) >> 1;
  for (let t = 0; t < n; t++) for (let k = 0; k < c.k; k++) {
    const s = t + k - pad; if (s < 0 || s >= n) continue;
    for (let i = 0; i < c.i; i++) {
      const v = x[s*c.i+i]; if (v === 0) continue;
      const w = (k*c.i+i) * c.o;
      for (let o = 0; o < c.o; o++) y[t*c.o+o] += v * c.W[w+o];
    }
  }
  const scale = Float32Array.from(c.g, (g, o) => g / Math.sqrt(c.v[o] + 0.001));
  for (let p = 0; p < y.length; p++) {
    const o = p % c.o;
    y[p] = Math.max(0, (y[p] + c.b[o] - c.m[o]) * scale[o] + c.be[o]);
  }
  return y;
}

function pool(x, n, ch) {
  const y = new Float32Array((n >> 1) * ch);
  for (let t = 0; t < n >> 1; t++) for (let c = 0; c < ch; c++)
    y[t*ch+c] = Math.max(x[2*t*ch+c], x[(2*t+1)*ch+c]);
  return y;
}

const linear = (x, d) => Float32Array.from({length: d.o}, (_, o) => {
  let s = d.b[o]; for (let i = 0; i < d.i; i++) s += x[i] * d.W[i*d.o+o]; return s;
});

function predict(models, x) {            // average of the five models
  const avg = new Array(15).fill(0);
  for (const {c, d1, d2} of models) {
    let h = conv1d(conv1d(x, 30, c[0]), 30, c[1]);
    h = conv1d(conv1d(pool(h, 30, 64), 15, c[2]), 15, c[3]);
    h = conv1d(pool(h, 15, 128), 7, c[4]);
    const feat = new Float32Array(512);
    for (let t = 0; t < 7; t++) for (let j = 0; j < 256; j++) {
      feat[j] += h[t*256+j] / 7; feat[256+j] = Math.max(feat[256+j], h[t*256+j]);
    }
    const z = linear(linear(feat, d1).map(v => Math.max(0, v)), d2);
    const e = Array.from(z, v => Math.exp(v - Math.max(...z))), sum = e.reduce((a, b) => a + b);
    e.forEach((v, i) => avg[i] += v / sum / models.length);
  }
  return avg;
}
if (typeof module !== "undefined") module.exports = {preprocess, loadModels, predict};
