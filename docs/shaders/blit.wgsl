// Draw the dream frame scaled to the canvas.
// The bottom 8 rows of the 64x64 frame are the CarRacing HUD strip (black with
// a few indicator blocks), not part of the scene, so only the first 56 rows are
// shown: the canvas is 512x448 and v is scaled by 56/64.
const CROP: f32 = 0.875;

@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var corners = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = corners[vi];
  var out: VOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5 * CROP);
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  return textureSample(tex, samp, in.uv);
}
