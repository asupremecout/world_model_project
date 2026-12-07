// Pack a 3x64x64 float image (channel-major) into an rgba8 texture.

@group(0) @binding(0) var<storage, read> img: array<f32>;
@group(0) @binding(1) var tex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= 64u || gid.y >= 64u) {
    return;
  }
  let i = gid.y * 64u + gid.x;
  let r = clamp(img[i], 0.0, 1.0);
  let g = clamp(img[4096u + i], 0.0, 1.0);
  let b = clamp(img[8192u + i], 0.0, 1.0);
  textureStore(tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(r, g, b, 1.0));
}
