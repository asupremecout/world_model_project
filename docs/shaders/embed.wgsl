// Token embedding: x[row, d] = bias[d] + sum_j W[d, j] * tok[row, j] + pos[row, d]

struct Params {
  n_tokens: u32,
  d_model: u32,
  d_token: u32,
  tok_off: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> tok: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> pos: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.n_tokens * p.d_model) {
    return;
  }
  let row = idx / p.d_model;
  let d = idx % p.d_model;

  let tok_base = p.tok_off + row * p.d_token;
  let w_base = d * p.d_token;
  var acc: f32 = b[d];
  for (var j: u32 = 0u; j < p.d_token; j = j + 1u) {
    acc = acc + w[w_base + j] * tok[tok_base + j];
  }
  y[row * p.d_model + d] = acc + pos[row * p.d_model + d];
}
