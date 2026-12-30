// The depth-discontinuity outline, transcribed from the OpenGL post-pass.
//
// An outline drawn from *depth* rather than from geometry: a fragment whose
// nearest neighbour within the brush radius is much closer than itself sits on
// a silhouette, whatever drew it. That is why it costs nothing per object and
// works identically on a cartoon, a surface and an impostor sphere -- including
// the impostors, whose silhouette is not in any triangle and which an edge
// detector over geometry would miss entirely.
//
// The `jump` comparison **linearises** the depth buffer, so `depth_jump` stays
// a fraction of scene depth instead of meaning something different at every
// distance. That form is the GL original's and is kept exactly: an outline that
// thickens as the camera pulls back is the classic sign of comparing raw
// non-linear depth.

struct Outline {
    // x depth_jump, y near/far ratio, z thickness in pixels, w unused
    params : vec4<f32>,
    colour : vec4<f32>,
    // x 1/width, y 1/height (of the texture), zw the drawn fraction of it
    texel  : vec4<f32>,
};

@group(0) @binding(0) var<uniform> o : Outline;
@group(1) @binding(0) var depthTex : texture_depth_2d;
@group(1) @binding(1) var depthSampler : sampler;

struct OutlineOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) uv         : vec2<f32>,
};

//: The brush radius is clamped so the inner loop is a compile-time constant and
//: the cost is predictable rather than scaling with a user setting.
const MAX_THICKNESS : i32 = 4;

@vertex
fn vs_outline(@builtin(vertex_index) vertexIndex : u32) -> OutlineOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let c = corners[vertexIndex];
    var out : OutlineOut;
    out.clip = vec4<f32>(c, 0.0, 1.0);
    out.uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
    return out;
}

@fragment
fn fs_outline(in: OutlineOut) -> @location(0) vec4<f32> {
    // PRD-128 WP7b: the frame may occupy only the top-left part of the depth
    // texture (dynamic resolution into fixed-size targets).
    let uv0 = in.uv * select(vec2<f32>(1.0), o.texel.zw, o.texel.z > 0.0);
    let d0 = textureSample(depthTex, depthSampler, uv0);
    if (d0 <= 1e-6) {
        discard;
    }
    var ds = d0;
    let thickness = o.params.z;
    let r2 = thickness * thickness;

    // Only the brush's own square: iterating the full 9x9 and
    // skipping by radius ran 81 iterations for the default 1-pixel outline.
    let steps = min(i32(ceil(thickness)), MAX_THICKNESS);
    for (var i = -steps; i <= steps; i = i + 1) {
        for (var j = -steps; j <= steps; j = j + 1) {
            let fi = f32(i);
            let fj = f32(j);
            if (fi * fi + fj * fj <= r2 && !(i == 0 && j == 0)) {
                let uv = uv0 + vec2<f32>(fi * o.texel.x, fj * o.texel.y);
                ds = max(ds, textureSampleLevel(depthTex, depthSampler, uv, 0));
            }
        }
    }

    let nf = o.params.y;
    let nf1 = 1.0 - nf;
    let d0_fwd = 1.0 - d0;
    let ds_fwd = 1.0 - ds;
    if (nf * (ds - d0) < o.params.x * (1.0 - nf1 * ds_fwd) * (1.0 - nf1 * d0_fwd)) {
        discard;
    }
    return o.colour;
}

// ---- PRD-128 WP2: the selection halo -------------------------------------------
//
// The same full-screen pass shape, over the selection mask instead of the depth
// (`render/halo.py`): a pixel *outside* the selection's visible surface within
// `params.z` output pixels of one inside it is drawn in the halo colour -- an
// outline that hugs what is selected, the way Chimera draws a selection,
// instead of PyMOL's square markers (which stay available). Drawn after the
// temporal resolve at output resolution, like the outline, so it is never
// accumulated and never resampled.

@group(1) @binding(2) var maskTex : texture_2d<f32>;
@group(1) @binding(3) var maskSampler : sampler;

//: The widest halo, in output pixels.
const MAX_HALO : i32 = 8;

//: The mask is 0 or 1, so "is any texel in this 2x2 block set" is "is their
//: bilinear average above zero": one filtered sample answers for four texels,
//: and a halo of radius 3 costs 16 samples instead of 49 loads.
@fragment
fn fs_halo(in: OutlineOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(maskTex));
    // The frame may occupy only the top-left part of the mask (WP7b).
    let frac = select(vec2<f32>(1.0), o.texel.zw, o.texel.z > 0.0);
    let p0 = in.uv * frac * dims;
    let here = textureSampleLevel(maskTex, maskSampler, (floor(p0) + 0.5) / dims, 0.0).r;
    if (here > 0.5) {
        discard;
    }
    let reach = o.params.z;
    let steps = min(i32(ceil(reach)), MAX_HALO);
    let r2 = (reach + 1.0) * (reach + 1.0);
    // Block corners every two texels: the sample at a texel corner averages
    // the 2x2 texels around it.
    for (var i = -steps; i <= steps; i = i + 2) {
        for (var j = -steps; j <= steps; j = j + 2) {
            let off = vec2<f32>(f32(i) + 0.5, f32(j) + 0.5);
            if (dot(off, off) > r2) {
                continue;
            }
            let q = (floor(p0) + vec2<f32>(0.5) + off * frac) / dims;
            if (textureSampleLevel(maskTex, maskSampler, q, 0.0).r > 1e-3) {
                return o.colour;
            }
        }
    }
    discard;
    // Unreachable, but WGSL's `discard` does not end a function: Tint (the
    // browser's compiler) rejects a function that ends in it with "missing
    // return at end of function", and the whole outline module with it
    //. naga accepts it, which is why the desktop never showed it.
    return vec4<f32>(0.0);
}
