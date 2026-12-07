// One LSTM cell step for all 256 hidden units.
// Gate order follows torch.nn.LSTM: i, f, g, o.

struct Params {
  hidden: u32,
  _a: u32,
  _b: u32,
  _c: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gih: array<f32>;
@group(0) @binding(2) var<storage, read> ghh: array<f32>;
@group(0) @binding(3) var<storage, read> cin: array<f32>;
@group(0) @binding(4) var<storage, read_write> cout: array<f32>;
@group(0) @binding(5) var<storage, read_write> hout: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let h = p.hidden;
  if (i >= h) {
    return;
  }

  let gi = gih[i] + ghh[i];
  let gf = gih[h + i] + ghh[h + i];
  let gg = gih[2u * h + i] + ghh[2u * h + i];
  let go = gih[3u * h + i] + ghh[3u * h + i];

  let in_gate = 1.0 / (1.0 + exp(-gi));
  let forget = 1.0 / (1.0 + exp(-gf));
  let cell = tanh(gg);
  let out_gate = 1.0 / (1.0 + exp(-go));

  let c = forget * cin[i] + in_gate * cell;
  cout[i] = c;
  hout[i] = out_gate * tanh(c);
}
