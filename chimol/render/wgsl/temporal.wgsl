// Temporal anti-aliasing and upscaling, and the FXAA fallback.
//
// TAA(U) -- the scheme of Karis, "High Quality Temporal Supersampling"
// (SIGGRAPH 2014), written from the talk's description: every frame is drawn
// with a sub-pixel jitter of the projection (a Halton(2,3) sequence), and one
// full-screen pass blends it into a history at *output* resolution:
//
//   1. the output pixel's position is reconstructed from the scene depth with
//      this frame's (unjittered) inverse camera, and projected with last
//      frame's -- the motion vector of a rigid scene is the camera's, so
//      nothing but depth and two matrices is needed;
//   2. the history is sampled there and, while anything moves, clamped to
//      the min/max of the 5-texel neighbourhood of the current frame (the colour
//      box), which is what keeps a disoccluded or recoloured pixel from
//      ghosting;
//   3. the two are blended with weight `w` for the current frame: 1/(n+1)
//      while the camera is still (an exact running mean over n jittered
//      frames -- supersampling, converged after `accumulate_samples`), a
//      fixed ~0.1 while it moves.
//
// The current frame may be smaller than the output (dynamic resolution); it is
// sampled bilinearly at the output pixel, so the pass is also the upscale.
// Silhouettes, overlays and the chrome are drawn after this pass at output
// resolution and never enter the history.
//
// FXAA -- a single-pass luma edge filter (after Lottes' published description
// of the technique): estimate the local contrast from the luma of the four
// neighbours, find the edge direction from the luma gradient, and average two
// taps along the edge, more strongly the higher the contrast. Used while
// moving when TAA is off, or always under `antialias fxaa`.

struct Params {
    inv_vp   : mat4x4<f32>,   // this frame's unjittered (view-proj)^-1
    prev_vp  : mat4x4<f32>,   // last frame's unjittered view-proj
    viewport : vec4<f32>,     // this frame's scene viewport, output pixels
    prev_viewport : vec4<f32>,
    out_size : vec4<f32>,     // output width, height; source width, height
    blend    : vec4<f32>,     // x current weight, y has history, z reversed-Z, w clamp
    src_uv   : vec4<f32>,     // xy the drawn fraction of the source texture, zw its size
    sharpen  : vec4<f32>,     // x the sharpening lobe's strength in [0, 1] (PRD-129 G4)
};

// Where output uv lands in the source texture: the frame was drawn into its
// top-left sub-rectangle, and bilinear taps must not reach
// past that rectangle's last texel into what an older frame left there.
fn src_uv(uv : vec2<f32>) -> vec2<f32> {
    let limit = (p.out_size.zw - vec2<f32>(0.5)) / p.src_uv.zw;
    return min(uv * p.src_uv.xy, limit);
}

@group(0) @binding(0) var<uniform> p : Params;
@group(0) @binding(1) var current : texture_2d<f32>;
@group(0) @binding(2) var history : texture_2d<f32>;
@group(0) @binding(3) var depth_tex : texture_depth_2d;
@group(0) @binding(4) var lin : sampler;

struct VsOut {
    @builtin(position) pos : vec4<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) i : u32) -> VsOut {
    // One triangle covering the target.
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out : VsOut;
    out.pos = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

struct TaaOut {
    @location(0) colour  : vec4<f32>,
    @location(1) history : vec4<f32>,
};

fn src_texel(uv : vec2<f32>) -> vec2<i32> {
    let size = p.out_size.zw;
    return clamp(vec2<i32>(floor(uv * size)), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
}

// The resolved colour of output pixel `pos` (the history and the frame).
fn taa_blend(pos : vec4<f32>) -> vec4<f32> {
    let uv = pos.xy / p.out_size.xy;
    let cur = textureSampleLevel(current, lin, src_uv(uv), 0.0);
    if (p.blend.y < 0.5) {
        return cur;
    }
    let c = src_texel(uv);
    // Reproject: this pixel's surface, seen by last frame's camera.
    let depth = textureLoad(depth_tex, c, 0);
    let vp = p.viewport;
    let ndc = vec2<f32>((pos.x - vp.x) / vp.z * 2.0 - 1.0,
                        1.0 - (pos.y - vp.y) / vp.w * 2.0);
    var world = p.inv_vp * vec4<f32>(ndc, depth, 1.0);
    world = world / world.w;
    let prev = p.prev_vp * world;
    var prev_uv = uv;
    if (prev.w > 1e-6) {
        let pn = prev.xy / prev.w;
        let pv = p.prev_viewport;
        let px = vec2<f32>(pv.x + (pn.x * 0.5 + 0.5) * pv.z,
                           pv.y + (0.5 - pn.y * 0.5) * pv.w);
        prev_uv = px / p.out_size.xy;
    }
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
        return cur;
    }
    var hist = textureSampleLevel(history, lin, prev_uv, 0.0);
    // The colour box guards a moving camera against ghosts. A still camera
    // over an unchanged scene (the host resets the history on any change)
    // has nothing to guard against, and clamping there would cap the
    // running mean at what one jittered frame can see -- the converged
    // picture would never get past ~3.5x less aliasing than a raw frame.
    if (p.blend.w > 0.5) {
        // The colour box: min/max of the current frame's neighbourhood. A
        // plus of five texels, not the 3x3: the corners rarely widen the
        // box, and the nine loads made this pass 1.2 ms at 1080p.
        let hi = vec2<i32>(p.out_size.zw) - vec2<i32>(1);
        let s0 = textureLoad(current, c, 0);
        let s1 = textureLoad(current, clamp(c + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
        let s2 = textureLoad(current, clamp(c - vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
        let s3 = textureLoad(current, clamp(c + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
        let s4 = textureLoad(current, clamp(c - vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
        let lo4 = min(s0, min(min(s1, s2), min(s3, s4)));
        let hi4 = max(s0, max(max(s1, s2), max(s3, s4)));
        hist = clamp(hist, lo4, hi4);
    }
    // The faster this pixel moved, the less its history can be trusted: a
    // reprojected edge is a few pixels off at a large step and the colour box
    // still admits it. Weighting the current frame up with the motion (in
    // output pixels) bounds the trail a fast turn leaves.
    var w = p.blend.x;
    if (p.blend.w > 0.5) {
        let speed = length((uv - prev_uv) * p.out_size.xy);
        w = max(w, clamp(speed * 0.05, 0.0, 0.8));
    }
    return mix(hist, cur, w);
}

@fragment
fn fs_taa(in : VsOut) -> TaaOut {
    let blended = taa_blend(in.pos);
    var out : TaaOut;
    out.colour = blended;
    out.history = blended;
    return out;
}

// The resolve when the sharpen pass follows (PRD-129 G4): the history only,
// which that pass reads and writes to the frame. The history itself is never
// sharpened, so the running mean does not compound the lobe frame by frame.
@fragment
fn fs_taa_history(in : VsOut) -> @location(0) vec4<f32> {
    return taa_blend(in.pos);
}

// Contrast-adaptive sharpening after the resolve (PRD-129 G4), written from
// AMD's published description of CAS/RCAS ("robust contrast-adaptive
// sharpening", FidelityFX FSR 1), not from its source. The ideas taken:
//
//   * a five-tap cross -- the pixel and its four edge neighbours -- and one
//     normalised negative lobe on the neighbours:
//         out = (c + w (n + s + e + w')) / (1 + 4 w),   w <= 0;
//   * one lobe for all three channels, so sharpening never shifts hue;
//   * the lobe is the largest that keeps the result inside a bound, chosen
//     per pixel, which is what makes the filter adapt to local contrast and
//     keeps it from ringing; and a fixed ceiling on |w| below the 1/4 pole.
//
// Where this differs from the published filter: the bound is the cross's own
// minimum and maximum (RCAS keeps the result inside [0, 1]). Against chimol's
// black background a [0, 1] bound leaves every silhouette unsharpened (the
// neighbourhood minimum is 0), and the local bound makes the overshoot zero
// by construction: no output pixel leaves the range of its five inputs.
//
// The local bound in closed form, per channel, with L = (n + s + e + w') - 4c:
// the result moves by -|w| L / (1 - 4|w|), and stays >= min when
// |w| <= (c - min) / (L + 4 (c - min)) (for L > 0), <= max when
// |w| <= (max - c) / (-L + 4 (max - c)) (for L < 0). The smallest over the
// channels is the lobe's limit.
//
// |w| at strength 1 (1 + 4w >= 1/4). Strength s gives |w| = ceiling * sqrt(s):
// the share of the detail a 50%-scale TAAU frame lost that comes back grows
// about as (|w| / ceiling)^1.6 (measured, PRD-129 G4), so the square root
// makes it roughly s (0.5 -> ~55%).
const SHARPEN_CEILING : f32 = 0.1875;

@fragment
fn fs_sharpen(in : VsOut) -> @location(0) vec4<f32> {
    let c = vec2<i32>(in.pos.xy);
    let hi = vec2<i32>(p.out_size.xy) - vec2<i32>(1);
    let mid = textureLoad(history, c, 0);
    let n = textureLoad(history, clamp(c - vec2<i32>(0, 1), vec2<i32>(0), hi), 0).rgb;
    let s = textureLoad(history, clamp(c + vec2<i32>(0, 1), vec2<i32>(0), hi), 0).rgb;
    let e = textureLoad(history, clamp(c + vec2<i32>(1, 0), vec2<i32>(0), hi), 0).rgb;
    let w = textureLoad(history, clamp(c - vec2<i32>(1, 0), vec2<i32>(0), hi), 0).rgb;
    let centre = mid.rgb;
    let lo = min(centre, min(min(n, s), min(e, w)));
    let up = max(centre, max(max(n, s), max(e, w)));
    let ring = n + s + e + w;
    let lap = ring - 4.0 * centre;
    // Per channel, the largest |w| that keeps the result in [lo, up].
    let below = centre - lo;
    let above = up - centre;
    let eps = vec3<f32>(1e-6);
    let lim_dark = select(vec3<f32>(1.0), below / max(lap + 4.0 * below, eps), lap > eps);
    let lim_light = select(vec3<f32>(1.0), above / max(-lap + 4.0 * above, eps), lap < -eps);
    let lim = min(lim_dark, lim_light);
    let limit = min(lim.x, min(lim.y, lim.z));
    let lobe = -min(sqrt(clamp(p.sharpen.x, 0.0, 1.0)) * SHARPEN_CEILING, limit);
    let sharp = (centre + lobe * ring) / (1.0 + 4.0 * lobe);
    // Rounding only: the lobe is already inside the bound.
    return vec4<f32>(clamp(sharp, lo, up), mid.a);
}

// Present the converged history unchanged (an idle frame after convergence).
@fragment
fn fs_present(in : VsOut) -> @location(0) vec4<f32> {
    let uv = in.pos.xy / p.out_size.xy;
    return textureSampleLevel(history, lin, uv, 0.0);
}

fn luma(c : vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn lum_at(uv : vec2<f32>) -> f32 {
    return luma(textureSampleLevel(current, lin, src_uv(uv), 0.0).rgb);
}

// The plain bilinear upscale of a reduced-scale frame (anti-aliasing off).
@fragment
fn fs_upscale(in : VsOut) -> @location(0) vec4<f32> {
    let uv = in.pos.xy / p.out_size.xy;
    return textureSampleLevel(current, lin, src_uv(uv), 0.0);
}

@fragment
fn fs_fxaa(in : VsOut) -> @location(0) vec4<f32> {
    let uv = in.pos.xy / p.out_size.xy;
    let t = 1.0 / p.out_size.zw;
    let centre = textureSampleLevel(current, lin, src_uv(uv), 0.0);
    let lc = luma(centre.rgb);
    let ln = lum_at(uv + vec2<f32>(0.0, -t.y));
    let ls = lum_at(uv + vec2<f32>(0.0, t.y));
    let lw = lum_at(uv + vec2<f32>(-t.x, 0.0));
    let le = lum_at(uv + vec2<f32>(t.x, 0.0));
    let lmin = min(lc, min(min(ln, ls), min(lw, le)));
    let lmax = max(lc, max(max(ln, ls), max(lw, le)));
    let range = lmax - lmin;
    // Not an edge: leave the pixel alone.
    if (range < max(0.0312, lmax * 0.125)) {
        return centre;
    }
    let lnw = lum_at(uv + vec2<f32>(-t.x, -t.y));
    let lne = lum_at(uv + vec2<f32>(t.x, -t.y));
    let lsw = lum_at(uv + vec2<f32>(-t.x, t.y));
    let lse = lum_at(uv + vec2<f32>(t.x, t.y));

    // Sub-pixel aliasing: how far the centre is from its neighbourhood.
    let lavg = (2.0 * (ln + ls + lw + le) + lnw + lne + lsw + lse) / 12.0;
    var sub = clamp(abs(lavg - lc) / range, 0.0, 1.0);
    sub = smoothstep(0.0, 1.0, sub);
    sub = sub * sub * 0.75;

    // Edge orientation from second differences across both axes.
    let horiz = abs(lnw + lsw - 2.0 * lw) + 2.0 * abs(ln + ls - 2.0 * lc) + abs(lne + lse - 2.0 * le);
    let vert = abs(lnw + lne - 2.0 * ln) + 2.0 * abs(lw + le - 2.0 * lc) + abs(lsw + lse - 2.0 * ls);
    let is_h = horiz >= vert;   // the edge runs horizontally: blend vertically
    let l1 = select(lw, ln, is_h);
    let l2 = select(le, ls, is_h);
    let g1 = l1 - lc;
    let g2 = l2 - lc;
    let steep1 = abs(g1) >= abs(g2);
    let grad = 0.25 * max(abs(g1), abs(g2));
    var step_len = select(t.x, t.y, is_h);
    var local_avg = 0.5 * (l2 + lc);
    if (steep1) {
        step_len = -step_len;
        local_avg = 0.5 * (l1 + lc);
    }
    // Walk along the edge, half a texel off it, until the luma leaves it.
    var cur = uv;
    if (is_h) { cur.y += step_len * 0.5; } else { cur.x += step_len * 0.5; }
    let off = select(vec2<f32>(0.0, t.y), vec2<f32>(t.x, 0.0), is_h);
    var uv1 = cur - off;
    var uv2 = cur + off;
    var end1 = lum_at(uv1) - local_avg;
    var end2 = lum_at(uv2) - local_avg;
    var done1 = abs(end1) >= grad;
    var done2 = abs(end2) >= grad;
    let quality = array<f32, 10>(1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
    for (var i = 0; i < 10; i = i + 1) {
        if (done1 && done2) { break; }
        if (!done1) {
            uv1 -= off * quality[i];
            end1 = lum_at(uv1) - local_avg;
            done1 = abs(end1) >= grad;
        }
        if (!done2) {
            uv2 += off * quality[i];
            end2 = lum_at(uv2) - local_avg;
            done2 = abs(end2) >= grad;
        }
    }
    let d1 = select(uv.y - uv1.y, uv.x - uv1.x, is_h);
    let d2 = select(uv2.y - uv.y, uv2.x - uv.x, is_h);
    let nearer1 = d1 < d2;
    let dmin = min(d1, d2);
    let span = max(d1 + d2, 1e-6);
    var edge_off = -dmin / span + 0.5;
    // Only blend towards the end whose luma moves the way the centre's does.
    let centre_smaller = lc < local_avg;
    let end_val = select(end2, end1, nearer1);
    if ((end_val < 0.0) == centre_smaller) {
        edge_off = 0.0;
    }
    let amount = max(edge_off, sub);
    var final_uv = uv;
    if (is_h) { final_uv.y += amount * step_len; } else { final_uv.x += amount * step_len; }
    return textureSampleLevel(current, lin, src_uv(final_uv), 0.0);
}
