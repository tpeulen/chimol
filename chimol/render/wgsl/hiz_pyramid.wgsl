// The depth pyramid for GPU culling: a max-depth mip chain in a
// storage buffer, every level appended after the previous one.
//
// Level 0 is half the depth target per axis (rounded up); each texel holds
// the *farthest* depth of the 2x2 pixels (or texels) below it, clamped at the
// edge so an odd row is covered twice rather than not at all. A texel at level
// L therefore bounds every pixel in a 2^(L+1) square, which is what the cull
// test (`gpu_cull.wgsl`) relies on. "Farthest" is min in Reversed-Z, max
// otherwise; the cleared value is the farthest there is, so empty screen
// occludes nothing.
//
// A buffer, not a texture: the reduction reads level L-1 while writing L, and
// a buffer needs no per-mip views or storage-texture formats.

struct Level {
    src_dims : vec2<u32>,   // the level (or depth target) read
    dst_dims : vec2<u32>,   // the level written
    src_off  : u32,
    dst_off  : u32,
    reversed : u32,
    pad      : u32,
};

@group(0) @binding(0) var<uniform> lv : Level;
@group(0) @binding(1) var depth_tex : texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> pyramid : array<f32>;

fn farther(a : f32, b : f32) -> f32 {
    if (lv.reversed == 1u) { return min(a, b); }
    return max(a, b);
}

@compute @workgroup_size(8, 8)
fn cs_from_depth(@builtin(global_invocation_id) gid : vec3<u32>) {
    if (gid.x >= lv.dst_dims.x || gid.y >= lv.dst_dims.y) {
        return;
    }
    let hi = lv.src_dims - vec2<u32>(1u);
    let p = gid.xy * 2u;
    let a = textureLoad(depth_tex, vec2<i32>(min(p, hi)), 0);
    let b = textureLoad(depth_tex, vec2<i32>(min(p + vec2<u32>(1u, 0u), hi)), 0);
    let c = textureLoad(depth_tex, vec2<i32>(min(p + vec2<u32>(0u, 1u), hi)), 0);
    let d = textureLoad(depth_tex, vec2<i32>(min(p + vec2<u32>(1u, 1u), hi)), 0);
    pyramid[lv.dst_off + gid.y * lv.dst_dims.x + gid.x] = farther(farther(a, b), farther(c, d));
}

@compute @workgroup_size(8, 8)
fn cs_down(@builtin(global_invocation_id) gid : vec3<u32>) {
    if (gid.x >= lv.dst_dims.x || gid.y >= lv.dst_dims.y) {
        return;
    }
    let hi = lv.src_dims - vec2<u32>(1u);
    let p = gid.xy * 2u;
    let w = lv.src_dims.x;
    let q0 = min(p, hi);
    let q1 = min(p + vec2<u32>(1u, 0u), hi);
    let q2 = min(p + vec2<u32>(0u, 1u), hi);
    let q3 = min(p + vec2<u32>(1u, 1u), hi);
    let a = pyramid[lv.src_off + q0.y * w + q0.x];
    let b = pyramid[lv.src_off + q1.y * w + q1.x];
    let c = pyramid[lv.src_off + q2.y * w + q2.x];
    let d = pyramid[lv.src_off + q3.y * w + q3.x];
    pyramid[lv.dst_off + gid.y * lv.dst_dims.x + gid.x] = farther(farther(a, b), farther(c, d));
}
