// Live stereo: two eyes, already drawn into textures of their
// own, laid into the scene column of the frame -- side by side, top over
// bottom, or as a red/cyan anaglyph. One full-screen triangle; pixels outside
// the scene column are left to the frame (the chrome goes over afterwards).
//
// Raw (no shading prelude): its own bind group, a sampler, two eye textures
// and a uniform.

struct StereoInfo {
    // The scene column in target pixels: x, y, width, height.
    viewport : vec4<f32>,
    // x: 0 side by side, 1 top over bottom, 2 anaglyph.
    mode : vec4<f32>,
};

@group(0) @binding(0) var eyeSampler : sampler;
@group(0) @binding(1) var leftEye : texture_2d<f32>;
@group(0) @binding(2) var rightEye : texture_2d<f32>;
@group(0) @binding(3) var<uniform> info : StereoInfo;

struct Out {
    @builtin(position) pos : vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i : u32) -> Out {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out : Out;
    out.pos = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in : Out) -> @location(0) vec4<f32> {
    let vp = info.viewport;
    let p = (in.pos.xy - vp.xy) / vp.zw;           // 0..1 across the column
    if (p.x < 0.0 || p.y < 0.0 || p.x >= 1.0 || p.y >= 1.0) {
        discard;
    }
    let mode = i32(info.mode.x + 0.5);
    if (mode == 2) {
        let l = textureSampleLevel(leftEye, eyeSampler, p, 0.0).rgb;
        let r = textureSampleLevel(rightEye, eyeSampler, p, 0.0).rgb;
        let luma = dot(l, vec3<f32>(0.299, 0.587, 0.114));
        return vec4<f32>(luma, r.g, r.b, 1.0);
    }
    if (mode == 1) {
        // Left eye over right: the top half is y < 0.5 in target pixels.
        if (p.y < 0.5) {
            return vec4<f32>(textureSampleLevel(leftEye, eyeSampler,
                                                vec2<f32>(p.x, p.y * 2.0), 0.0).rgb, 1.0);
        }
        return vec4<f32>(textureSampleLevel(rightEye, eyeSampler,
                                            vec2<f32>(p.x, p.y * 2.0 - 1.0), 0.0).rgb, 1.0);
    }
    if (p.x < 0.5) {
        return vec4<f32>(textureSampleLevel(leftEye, eyeSampler,
                                            vec2<f32>(p.x * 2.0, p.y), 0.0).rgb, 1.0);
    }
    return vec4<f32>(textureSampleLevel(rightEye, eyeSampler,
                                        vec2<f32>(p.x * 2.0 - 1.0, p.y), 0.0).rgb, 1.0);
}
