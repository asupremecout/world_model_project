// Y = act(X * W^T + b), optionally added onto the previous Y (residual).
// X is [n_rows, n_in] starting at element x_off, W is [n_out, n_in], Y is
// [n_rows, n_out] starting at y_off.
// act: 0 identity, 1 relu, 2 gelu, 3 tanh.

struct Params {
  n_in: u32,
  n_out: u32,
  n_rows: u32,
  act: u32,
  x_off: u32,
  y_off: u32,
  residual: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.n_rows * p.n_out) {
    return;
  }
  let row = idx / p.n_out;
  let col = idx % p.n_out;

  let x_base = p.x_off + row * p.n_in;
  let w_base = col * p.n_in;
  var acc: f32 = b[col];
  for (var j: u32 = 0u; j < p.n_in; j = j + 1u) {
    acc = acc + w[w_base + j] * x[x_base + j];
  }

  if (p.act == 1u) {
    acc = max(acc, 0.0);
  } else if (p.act == 2u) {
    acc = 0.5 * acc * (1.0 + tanh(0.7978845608 * (acc + 0.044715 * acc * acc * acc)));
  } else if (p.act == 3u) {
    acc = tanh(acc);
  }

  let y_idx = p.y_off + row * p.n_out + col;
  if (p.residual == 1u) {
    y[y_idx] = y[y_idx] + acc;
  } else {
    y[y_idx] = acc;
  }
}
