// context[query, h*hdim+d] = sum_k att[h, query, k] * v[k, h*hdim+d]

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
@group(0) @binding(2) var<storage, read> att: array<f32>;
@group(0) @binding(3) var<storage, read_write> ctx: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.n * p.d_model) {
    return;
  }
  let q = idx / p.d_model;
  let col = idx % p.d_model;
  let h = col / p.hdim;
  let d = col % p.hdim;

  let att_base = h * p.att_stride + q * p.n;
  var acc: f32 = 0.0;
  for (var k: u32 = 0u; k < p.n; k = k + 1u) {
    let w = att[att_base + k];
    if (w != 0.0) {
      acc = acc + w * qkv[k * (3u * p.d_model) + 2u * p.d_model + h * p.hdim + d];
    }
  }
  ctx[q * p.d_model + col] = acc;
}
