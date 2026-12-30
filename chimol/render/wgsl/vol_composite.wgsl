// The volume's composite pass: one fullscreen draw that turns the ray
// accumulation texture into picture pixels.
//
// `vol_ray.wgsl` marches each tile into an offscreen rgba16float target --
// MIP tiles write their local maximum raw and the pass blends MAX, composite
// tiles write their slab's over-composited rgba and the pass blends
// src-alpha in back-to-front order -- and this shader applies, exactly once
// per pixel, what had to be applied once per *volume* to be correct:
//
//   * MIP (`u.chunkRange.w >= 0.5`): the transfer-function LUT at the
//     accumulated maximum, then gamma (Vaa3D's brightness slider: the
//     exponent is `gamma` directly, <1 brightens mid-tones). Applying the
//     LUT per tile and src-alpha blending the results composited
//     LUT(max1) over LUT(max2) instead of taking the max, and applied
//     gamma to already-blended colours -- both gone.
//   * Composite: the accumulated rgba straight through, gamma on rgb.
//
// Uniform fields this pipeline owns (the block is the shared one):
//
//   u.clipInfo.yz        the accumulation target's size in pixels
//   u.chunkRot[2].x      gamma
//   u.chunkRange.w       1 = MIP accumulation, 0 = composite accumulation
//
// Group 1: {accumulation texture, its sampler, the LUT, the LUT sampler}.
//
// No depth attachment: occlusion was already resolved per-ray -- the
// accumulation pass tests each tile against the frame's stored depth, so
// rays behind opaque geometry never contribute -- which makes the blend
// over the frame exactly the veil semantics the inline draws had.
//
// Prefixed with `shading.wgsl` for the uniform block.

struct QuadOut {
    @builtin(position) clip : vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> QuadOut {
    // A fullscreen triangle: one draw, no index buffer, covers the viewport.
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out : QuadOut;
    out.clip = vec4<f32>(corners[vi], 0.0, 1.0);
    return out;
}

@group(1) @binding(0) var accum : texture_2d<f32>;
@group(1) @binding(1) var accumSampler : sampler;
@group(1) @binding(2) var lut : texture_2d<f32>;
@group(1) @binding(3) var lutSampler : sampler;

@fragment
fn fs_main(in : QuadOut) -> @location(0) vec4<f32> {
    // @builtin(position) is target pixels; the accumulation texture is the
    // same size as the target, so the texel under this pixel is uv = pos/size.
    let size = vec2<f32>(u.clipInfo.y, u.clipInfo.z);
    let acc = textureSample(accum, accumSampler, in.clip.xy / max(size, vec2<f32>(1e-6)));
    let gamma = max(u.chunkRot[2].x, 0.1);
    if (u.chunkRange.w >= 0.5) {
        let t = clamp(acc.r, 0.0, 1.0);
        let colour = textureSample(lut, lutSampler, vec2<f32>(t, 0.5));
        if (colour.a <= 0.002) {
            discard;
        }
        return vec4<f32>(pow(colour.rgb, vec3<f32>(gamma)), colour.a);
    }
    if (acc.a <= 0.002) {
        discard;
    }
    // The accumulation holds the PREMULTIPLIED over-chain (P, A); this
    // pass blends with src-alpha, so the straight colour P/A is what
    // makes the frame receive P -- returning P directly would apply the
    // opacity twice (the SMLM b-squared lesson, volume edition).
    return vec4<f32>(pow(acc.rgb / max(acc.a, 1e-4), vec3<f32>(gamma)),
                     acc.a);
}
