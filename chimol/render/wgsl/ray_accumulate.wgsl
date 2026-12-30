// Progressive ray tracing on the GPU (PRD-128 WP6/WP13, round 5): the running
// mean of jittered one-sample traces, kept on the device and laid into the
// scene column -- no readback, so it runs in a page as on the desktop.
//
// `accumulate` (compute) takes one trace's output (linear RGB in [0, 1] and a
// hit mask, `raytrace.wgsl`'s `pixels`), finishes it exactly as
// `raytracer.trace` finishes it on the host -- clip to [0, 255] and truncate,
// the background where nothing was hit, PyMOL's colour blend rounded half to
// even -- and adds it to the running sum. `vs_blit`/`fs_blit` (render) lay the
// rounded mean, sum / samples, into the scene column, one sample per pixel.
// Only storage buffers: no storage texture, which the engine's GPU seam does
// not name.
//
// Raw (no shading prelude): its own bind group per entry point.

struct AccumInfo {
    // x: width, y: height, z: samples so far including this one, w: 1 = colour blend
    size : vec4<u32>,
    // The background, 0-255 (already gamma-adjusted as the host does).
    background : vec4<f32>,
    // The colour blend's red, green, blue parts.
    blend : vec4<f32>,
};

@group(0) @binding(0) var<storage, read> samplePixels : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> accum : array<vec4<f32>>;
@group(0) @binding(2) var<uniform> info : AccumInfo;

@compute @workgroup_size(64)
fn accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 4194240u;  // rows of 65535 workgroups of 64
    if (i >= info.size.x * info.size.y) {
        return;
    }
    let f = samplePixels[i];
    var c = floor(clamp(f.rgb * 255.0, vec3<f32>(0.0), vec3<f32>(255.0)));
    if (!(f.a > 0.0)) {
        c = info.background.rgb;
    }
    if (info.size.w == 1u) {
        let r = info.blend.x * c.r;
        let g = info.blend.y * c.g;
        let b = info.blend.z * c.b;
        c = vec3<f32>(max(c.r, max(g, b)), max(c.g, max(r, b)), max(c.b, max(g, r)));
        c = clamp(round(c), vec3<f32>(0.0), vec3<f32>(255.0));
    }
    var sum = c;
    if (info.size.z > 1u) {
        sum = accum[i].rgb + c;
    }
    accum[i] = vec4<f32>(sum, 0.0);
}

struct BlitInfo {
    // The scene column in target pixels: x, y, width, height.
    viewport : vec4<f32>,
    // x: traced width, y: traced height, z: samples in the sum
    size : vec4<u32>,
};

@group(0) @binding(4) var<storage, read> traced : array<vec4<f32>>;
@group(0) @binding(5) var<uniform> blit : BlitInfo;

struct BlitOut {
    @builtin(position) pos : vec4<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) i : u32) -> BlitOut {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out : BlitOut;
    out.pos = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_blit(in : BlitOut) -> @location(0) vec4<f32> {
    let vp = blit.viewport;
    let p = (in.pos.xy - vp.xy) / vp.zw;
    if (p.x < 0.0 || p.y < 0.0 || p.x >= 1.0 || p.y >= 1.0) {
        discard;
    }
    let size = vec2<f32>(f32(blit.size.x), f32(blit.size.y));
    let texel = vec2<u32>(min(floor(p * size), size - vec2<f32>(1.0)));
    let sum = traced[texel.y * blit.size.x + texel.x].rgb;
    let mean = round(sum / f32(max(blit.size.z, 1u)));
    return vec4<f32>(mean / 255.0, 1.0);
}
