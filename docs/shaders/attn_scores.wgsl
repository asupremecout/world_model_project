// Causal attention weights. One invocation per (head, query).
// qkv row layout: [q(192) | k(192) | v(192)], head h owns dims h*48 .. h*48+47.
// att layout: (head * n + query) * n + key.

struct Params {
  n: u32,
  heads: u32,
  hdim: u32,
  d_model: u32,
  att_stride: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> att: array<f32>;

fn qkv_at(row: u32, col: u32) -> f32 {
  return qkv[row * (3u * p.d_model) + col];
}

fn dot_qk(h: u32, qi: u32, ki: u32) -> f32 {
  let q_base = h * p.hdim;
  var acc: f32 = 0.0;
  for (var d: u32 = 0u; d < p.hdim; d = d + 1u) {
    acc = acc + qkv_at(qi, q_base + d) * qkv_at(ki, p.d_model + q_base + d);
  }
  return acc;
}

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let hq = gid.x;
  let h = hq / p.n;
  let q = hq % p.n;
  if (h >= p.heads) {
    return;
  }

  let scale = 1.0 / sqrt(f32(p.hdim));
  let base = h * p.att_stride + q * p.n;

  var max_v: f32 = -1e30;
  for (var k: u32 = 0u; k <= q; k = k + 1u) {
    max_v = max(max_v, dot_qk(h, q, k) * scale);
  }

  var sum: f32 = 0.0;
  for (var k: u32 = 0u; k <= q; k = k + 1u) {
    sum = sum + exp(dot_qk(h, q, k) * scale - max_v);
  }

  for (var k: u32 = 0u; k < p.n; k = k + 1u) {
    if (k <= q) {
      att[base + k] = exp(dot_qk(h, q, k) * scale - max_v) / sum;
    } else {
      att[base + k] = 0.0;
    }
  }
}
