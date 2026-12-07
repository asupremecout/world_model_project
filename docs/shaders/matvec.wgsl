// y[i] = bias[i] + sum_j W[i, j] * x[j]
// W is row-major with shape [n_out, n_in], matching torch.nn.Linear.
// act: 0 = identity, 1 = relu.

struct Params {
  n_in: u32,
  n_out: u32,
  act: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n_out) {
    return;
  }

  let row = i * p.n_in;
  var acc: f32 = b[i];
  for (var j: u32 = 0u; j < p.n_in; j = j + 1u) {
    acc = acc + w[row + j] * x[j];
  }

  if (p.act == 1u) {
    acc = max(acc, 0.0);
  }
  y[i] = acc;
}
