// Transposed convolution, gather form, no padding.
//   out_h = (in_h - 1) * stride + k
//   out[oc, oy, ox] = bias[oc] + sum_{ic, ky, kx} in[ic, iy, ix] * w[ic, oc, ky, kx]
// with iy = (oy - ky) / stride when the division is exact and in range.
// Weight layout follows torch.nn.ConvTranspose2d: [in_c, out_c, k, k].
// act: 0 = identity, 1 = relu.

struct Params {
  in_c: u32,
  out_c: u32,
  in_h: u32,
  in_w: u32,
  out_h: u32,
  out_w: u32,
  k: u32,
  stride: u32,
  act: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = p.out_c * p.out_h * p.out_w;
  if (idx >= total) {
    return;
  }

  let ox = idx % p.out_w;
  let oy = (idx / p.out_w) % p.out_h;
  let oc = idx / (p.out_w * p.out_h);

  var acc: f32 = b[oc];

  for (var ky: u32 = 0u; ky < p.k; ky = ky + 1u) {
    if (oy < ky || (oy - ky) % p.stride != 0u) {
      continue;
    }
    let iy = (oy - ky) / p.stride;
    if (iy >= p.in_h) {
      continue;
    }
    for (var kx: u32 = 0u; kx < p.k; kx = kx + 1u) {
      if (ox < kx || (ox - kx) % p.stride != 0u) {
        continue;
      }
      let ix = (ox - kx) / p.stride;
      if (ix >= p.in_w) {
        continue;
      }
      let spatial = iy * p.in_w + ix;
      for (var ic: u32 = 0u; ic < p.in_c; ic = ic + 1u) {
        let wi = ((ic * p.out_c + oc) * p.k + ky) * p.k + kx;
        acc = acc + x[ic * p.in_h * p.in_w + spatial] * w[wi];
      }
    }
  }

  if (p.act == 1u) {
    acc = max(acc, 0.0);
  } else if (p.act == 2u) {
    acc = 1.0 / (1.0 + exp(-acc));
  }
  y[idx] = acc;
}
