// LayerNorm over the last dimension, per row.

struct Params {
  dim: u32,
  n_rows: u32,
  x_off: u32,
  y_off: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gain: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= p.n_rows) {
    return;
  }
  let base = p.x_off + row * p.dim;

  var mean: f32 = 0.0;
  for (var i: u32 = 0u; i < p.dim; i = i + 1u) {
    mean = mean + x[base + i];
  }
  mean = mean / f32(p.dim);

  var var_: f32 = 0.0;
  for (var i: u32 = 0u; i < p.dim; i = i + 1u) {
    let d = x[base + i] - mean;
    var_ = var_ + d * d;
  }
  var_ = var_ / f32(p.dim);
  let inv = 1.0 / sqrt(var_ + p.eps);

  let out_base = p.y_off + row * p.dim;
  for (var i: u32 = 0u; i < p.dim; i = i + 1u) {
    y[out_base + i] = (x[base + i] - mean) * inv * gain[i] + bias[i];
  }
}
