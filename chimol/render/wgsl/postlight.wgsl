// Quality-path lighting over a finished frame: key-light shadows
// from a cached shadow map, contact shadows, and screen-space ambient
// occlusion. One full-screen pass whose output *multiplies* the colour
// (blend: src * dst), so it composes with whatever the frame drew and costs
// nothing when it is not selected -- the performance preset keeps the baked
// per-vertex shadow and occlusion and never runs this.
//
// Everything is computed from the scene depth: the pixel's view-space
// position is reconstructed with the (jittered) inverse projection, so under
// temporal accumulation the PCF taps and the AO kernel, rotated by the frame
// index, average out to a smooth result.
//
// - Shadow map (cached; re-rendered only when the light, the camera's
//   rotation or the scene changes): the view-space point is taken to the
//   light's clip space and compared, over a 3x3 PCF, with the nearest
//   occluder the map holds. Reversed-Z: larger is nearer the light.
// - Contact shadows (Bend Studio's description, 2020): a short march from
//   the point toward the light through the *camera's* depth -- what the map's
//   resolution cannot resolve, a hair from the surface.
// - Ambient occlusion: GTAO (Jimenez, Wu, Pesce, Jarabo 2016, "Practical
//   Realtime Strategies for Accurate Indirect Occlusion"), at **half
//   resolution** in its own pass (`fs_gtao`): per pixel, one or two slices
//   through the view vector, a horizon search along each side of each slice
//   through the depth buffer, and the cosine-weighted visibility of the arc
//   between the two horizons, integrated in closed form against the normal
//   projected into the slice. The slice angle and the sample within the 2x2
//   block it stands for rotate per frame, and the result is accumulated in a
//   half-resolution history while the view is still (reset on any change).
//   `fs_post` brings it to full resolution with a depth-aware upsample: the
//   four nearest half-resolution texels, weighted bilinearly and by how close
//   their depth is to the pixel's, so occlusion does not bleed across a
//   silhouette. On top of the baked occlusion, not instead.

struct Post {
    proj      : mat4x4<f32>,   // camera projection (jittered as drawn)
    invProj   : mat4x4<f32>,
    lightClip : mat4x4<f32>,   // view space -> the shadow map's clip space
    viewport  : vec4<f32>,     // scene viewport in target pixels
    lightDir  : vec4<f32>,     // xyz toward the key light (view), w contact length
    params    : vec4<f32>,     // x shadow strength, y depth bias, z ao strength, w ao radius
    flags     : vec4<f32>,     // x map on, y contact steps, z ao samples, w frame index
    mapInfo   : vec4<f32>,     // x map size, y reversed-Z, zw spare
    // GTAO: x steps per side, y slices, z history weight (1 = reset),
    // w which of the 2x2 full-resolution pixels this frame samples (0..3)
    ao        : vec4<f32>,
    // x 1 when the half-resolution AO texture holds this frame's result
    // (fs_post reads it), yzw spare
    aoInfo    : vec4<f32>,
};

@group(0) @binding(0) var<uniform> p : Post;
@group(0) @binding(1) var sceneDepth : texture_depth_2d;
@group(0) @binding(2) var shadowMap : texture_depth_2d;
// The half-resolution occlusion (r: occlusion, g: view-space z of the sample):
// read by fs_gtao as the history, by fs_post as this frame's result.
@group(0) @binding(3) var aoTex : texture_2d<f32>;

@vertex
fn vs_full(@builtin(vertex_index) i : u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn is_background(d : f32) -> bool {
    if (p.mapInfo.y > 0.5) { return d <= 0.0; }
    return d >= 1.0;
}

fn view_at(pix : vec2<f32>, d : f32) -> vec3<f32> {
    let vp = p.viewport;
    let ndc = vec2<f32>((pix.x - vp.x) / vp.z * 2.0 - 1.0, 1.0 - (pix.y - vp.y) / vp.w * 2.0);
    let v = p.invProj * vec4<f32>(ndc, d, 1.0);
    return v.xyz / v.w;
}

// The target pixel and depth a view-space point projects to.
fn project(v : vec3<f32>) -> vec3<f32> {
    let c = p.proj * vec4<f32>(v, 1.0);
    let ndc = c.xyz / c.w;
    let vp = p.viewport;
    return vec3<f32>(vp.x + (ndc.x * 0.5 + 0.5) * vp.z, vp.y + (0.5 - ndc.y * 0.5) * vp.w, ndc.z);
}

fn depth_at(pix : vec2<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(sceneDepth));
    let q = clamp(vec2<i32>(pix), vec2<i32>(0), size - vec2<i32>(1));
    return textureLoad(sceneDepth, q, 0);
}

// a in front of b (nearer the camera)?
fn nearer(a : f32, b : f32) -> bool {
    if (p.mapInfo.y > 0.5) { return a > b; }
    return a < b;
}

fn hash(v : vec2<f32>) -> f32 {
    return fract(sin(dot(v, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

// The surface normal from the depth of the neighbours, taking on each axis
// the side with the smaller depth step so a silhouette does not bend it.
fn normal_at(v : vec3<f32>, pix : vec2<f32>) -> vec3<f32> {
    let r = view_at(pix + vec2<f32>(1.0, 0.0), depth_at(pix + vec2<f32>(1.0, 0.0)));
    let l = view_at(pix - vec2<f32>(1.0, 0.0), depth_at(pix - vec2<f32>(1.0, 0.0)));
    let u = view_at(pix + vec2<f32>(0.0, 1.0), depth_at(pix + vec2<f32>(0.0, 1.0)));
    let dn = view_at(pix - vec2<f32>(0.0, 1.0), depth_at(pix - vec2<f32>(0.0, 1.0)));
    let dx = select(v - l, r - v, abs(r.z - v.z) < abs(v.z - l.z));
    let dy = select(v - dn, u - v, abs(u.z - v.z) < abs(v.z - dn.z));
    var n = normalize(cross(dy, dx));
    if (dot(n, -v) < 0.0) { n = -n; }
    return n;
}

fn map_shadow(v : vec3<f32>, n : vec3<f32>) -> f32 {
    // A surface turned away from the key light is already dark from the
    // lighting; shadowing it again only adds acne along the terminator.
    let ndl = dot(n, normalize(p.lightDir.xyz));
    if (ndl <= 0.05) {
        return 0.0;
    }
    // Slope-scaled bias: the more grazing the light, the more depth one map
    // texel spans across the surface.
    let slope = min(sqrt(max(1.0 - ndl * ndl, 0.0)) / ndl, 6.0);
    let bias = p.params.y * (1.0 + 2.0 * slope);
    let c = p.lightClip * vec4<f32>(v, 1.0);
    let l = c.xyz / c.w;
    let uv = vec2<f32>(l.x * 0.5 + 0.5, 0.5 - l.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return 0.0;
    }
    let size = p.mapInfo.x;
    let centre = uv * size;
    // A 3x3 PCF, its grid rotated per frame so accumulation smooths it.
    let angle = p.flags.w * 2.399963;
    let rot = mat2x2<f32>(cos(angle), sin(angle), -sin(angle), cos(angle));
    var shadow = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let o = rot * vec2<f32>(f32(i), f32(j));
            let q = clamp(vec2<i32>(centre + o), vec2<i32>(0), vec2<i32>(i32(size) - 1));
            let occluder = textureLoad(shadowMap, q, 0);
            if (p.mapInfo.y > 0.5) {
                shadow += select(0.0, 1.0, occluder > l.z + bias);
            } else {
                shadow += select(0.0, 1.0, occluder < l.z - bias);
            }
        }
    }
    return shadow / 9.0;
}

fn contact_shadow(v : vec3<f32>, pix : vec2<f32>) -> f32 {
    let steps = i32(p.flags.y);
    if (steps <= 0) { return 0.0; }
    let dir = normalize(p.lightDir.xyz);
    let len = p.lightDir.w;
    let jitter = hash(pix + vec2<f32>(p.flags.w));
    for (var k = 1; k <= steps; k = k + 1) {
        let t = (f32(k) - jitter) / f32(steps) * len;
        let q = project(v + dir * t);
        let d = depth_at(q.xy);
        if (nearer(d, q.z) && !is_background(d)) {
            // Only an occluder in front by more than a step and less than the
            // march: a surface far in front is a different object, and one a
            // hair in front is this surface's own curvature.
            let s = view_at(q.xy, d);
            let gap = s.z - (v.z + dir.z * t);
            if (gap > len / f32(steps) && gap < len) {
                return 1.0;
            }
        }
    }
    return 0.0;
}

const PI : f32 = 3.14159265;
const ANGLE_BIAS : f32 = 0.15;

// The pixels a world length spans at view depth z, along y.
fn pixels_per_unit(z : f32) -> f32 {
    let scale = p.proj[1][1] * 0.5 * p.viewport.w;
    if (p.proj[2][3] == 0.0) {
        return scale;                 // orthographic
    }
    return scale / max(-z, 1e-6);
}

// GTAO's visibility at view point v with normal n (1 = open sky).
fn gtao_visibility(v : vec3<f32>, n : vec3<f32>, pix : vec2<f32>) -> f32 {
    let steps = i32(p.ao.x);
    let slices = i32(p.ao.y);
    let radius = p.params.w;
    let r_px = min(radius * pixels_per_unit(v.z), 0.25 * p.viewport.w);
    if (r_px < 1.0 || steps <= 0 || slices <= 0) {
        return 1.0;
    }
    var V = normalize(-v);
    if (p.proj[2][3] == 0.0) {
        V = vec3<f32>(0.0, 0.0, 1.0); // orthographic: the view vector is the axis
    }
    let noise = hash(pix);
    let rotate = fract(p.flags.w * 0.618034);
    var visibility = 0.0;
    for (var s = 0; s < slices; s = s + 1) {
        let phi = (f32(s) + fract(noise + rotate)) * PI / f32(slices);
        let dir2 = vec2<f32>(cos(phi), sin(phi));
        // Pixel y runs down, view y up.
        let omega = vec3<f32>(dir2.x, -dir2.y, 0.0);
        let axis = normalize(cross(omega, V));
        let n_proj = n - axis * dot(n, axis);
        let n_len = length(n_proj);
        if (n_len < 1e-4) {
            visibility = visibility + 1.0;
            continue;
        }
        let ortho_dir = omega - V * dot(omega, V);
        let cos_n = clamp(dot(n_proj / n_len, V), -1.0, 1.0);
        let n_ang = sign(dot(n_proj, ortho_dir)) * acos(cos_n);
        var h = vec2<f32>(-1.0, -1.0);   // max horizon cosines, side -1 and +1
        let jitter = fract(noise * 7.31 + rotate);
        for (var side = 0; side < 2; side = side + 1) {
            let sgn = select(-1.0, 1.0, side == 1);
            var best = -1.0;
            for (var k = 0; k < steps; k = k + 1) {
                let t = (f32(k) + jitter) / f32(steps);
                let offset = dir2 * sgn * max(t * r_px, 1.0);
                let q = pix + offset;
                let d = depth_at(q);
                if (is_background(d)) {
                    continue;
                }
                let delta = view_at(q, d) - v;
                let dist = length(delta);
                if (dist < 1e-6) {
                    continue;
                }
                // Past the radius a sample fades to "no horizon", gone at twice it.
                let fall = clamp(2.0 - dist / radius, 0.0, 1.0);
                best = max(best, mix(-1.0, dot(delta / dist, V), fall));
            }
            if (side == 0) { h.x = best; } else { h.y = best; }
        }
        var h1 = -acos(clamp(h.x, -1.0, 1.0));
        var h2 = acos(clamp(h.y, -1.0, 1.0));
        h1 = n_ang + max(h1 - n_ang, -0.5 * PI);
        h2 = n_ang + min(h2 - n_ang, 0.5 * PI);
        // An angle bias: an occluder less than ~9 degrees above the tangent
        // plane is the surface's own curvature seen through a normal rebuilt
        // from depth, not an occluder -- without it every sphere's silhouette
        // came back with a dark rim.
        let lo = n_ang - 0.5 * PI;
        let hi = n_ang + 0.5 * PI;
        h1 = lo + max(h1 - lo - ANGLE_BIAS, 0.0);
        h2 = hi - max(hi - h2 - ANGLE_BIAS, 0.0);
        let sin_n = sin(n_ang);
        let arc = 0.25 * (-cos(2.0 * h1 - n_ang) + cos_n + 2.0 * h1 * sin_n)
                + 0.25 * (-cos(2.0 * h2 - n_ang) + cos_n + 2.0 * h2 * sin_n);
        visibility = visibility + n_len * arc;
    }
    return clamp(visibility / f32(slices), 0.0, 1.0);
}

// Half resolution: texel q stands for the 2x2 full-resolution block at 2q,
// sampled at one of its pixels per frame.
@fragment
fn fs_gtao(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
    let q = floor(pos.xy);
    let which = u32(p.ao.w);
    let sub = vec2<f32>(f32(which & 1u), f32((which >> 1u) & 1u));
    let pix = p.viewport.xy + 2.0 * q + sub + vec2<f32>(0.5);
    let d = depth_at(pix);
    if (is_background(d)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let v = view_at(pix, d);
    let n = normal_at(v, pix);
    var occlusion = 1.0 - gtao_visibility(v, n, pix);
    // Accumulate while the view is still: the history texel holds the same
    // block's running mean, unless what it saw was another surface.
    let w = p.ao.z;
    if (w < 0.999) {
        let prev = textureLoad(aoTex, vec2<i32>(q), 0);
        if (prev.g < 0.0 && abs(prev.g - v.z) < 0.02 * abs(v.z) + 1e-4) {
            occlusion = mix(prev.r, occlusion, w);
        }
    }
    return vec4<f32>(occlusion, v.z, 0.0, 1.0);
}

// fs_post's occlusion: the half-resolution result, upsampled with weights
// that refuse texels of a different surface.
fn upsampled_occlusion(v : vec3<f32>, pix : vec2<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(aoTex));
    let f = (pix - p.viewport.xy) * 0.5 - vec2<f32>(0.5);
    let base = floor(f);
    let t = f - base;
    var total = 0.0;
    var weight = 0.0;
    var nearest = 0.0;
    var nearest_gap = 1e30;
    for (var j = 0; j < 2; j = j + 1) {
        for (var i = 0; i < 2; i = i + 1) {
            let c = clamp(vec2<i32>(base) + vec2<i32>(i, j), vec2<i32>(0), size - vec2<i32>(1));
            let texel = textureLoad(aoTex, c, 0);
            if (texel.a < 0.5) {
                continue;              // background in the half-resolution pass
            }
            let bil = select(1.0 - t.x, t.x, i == 1) * select(1.0 - t.y, t.y, j == 1);
            let gap = abs(texel.g - v.z) / max(abs(v.z), 1e-6);
            let wz = 1.0 / (1.0 + gap * gap * 2500.0);   // ~1 within 1%, small past 5%
            total = total + texel.r * bil * wz;
            weight = weight + bil * wz;
            if (gap < nearest_gap) {
                nearest_gap = gap;
                nearest = texel.r;
            }
        }
    }
    if (weight < 1e-4) {
        return nearest;
    }
    return total / weight;
}

@fragment
fn fs_post(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
    let pix = pos.xy;
    let d = depth_at(pix);
    if (is_background(d)) {
        return vec4<f32>(1.0);
    }
    let v = view_at(pix, d);
    let n = normal_at(v, pix);
    var shadow = 0.0;
    if (p.flags.x > 0.5) {
        shadow = map_shadow(v, n);
    }
    // A surface turned away from the key light is already dark from it, and
    // a march from it toward the light runs straight into its own depth; the
    // contact march only adds what the map missed on the lit side.
    let ndl = dot(n, normalize(p.lightDir.xyz));
    if (ndl > 0.05) {
        // Faded in from the terminator: near it a convex surface's own depth
        // sits in front of a ray that leaves it almost tangentially.
        let fade = smoothstep(0.05, 0.35, ndl);
        shadow = max(shadow, fade * contact_shadow(v + n * (0.02 * p.lightDir.w), pix));
    }
    var occlusion = 0.0;
    if (p.aoInfo.x > 0.5) {
        occlusion = upsampled_occlusion(v, pix);
    }
    let f = (1.0 - p.params.x * shadow) * (1.0 - p.params.z * occlusion);
    return vec4<f32>(f, f, f, 1.0);
}

// ---- PRD-128 WP8: the order-independent transparency composite -------------------
//
// Not lighting, but the same kind of pass -- full screen, its own layout, raw
// -- so it lives here rather than in a file of its own. `render/oit.py`.
@group(0) @binding(4) var oitAccum : texture_2d<f32>;
@group(0) @binding(5) var oitReveal : texture_2d<f32>;

@fragment
fn fs_oit_composite(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
    let q = vec2<i32>(pos.xy);
    let reveal = textureLoad(oitReveal, q, 0).r;
    if (reveal >= 0.9999) {
        discard;                         // nothing translucent here
    }
    let accum = textureLoad(oitAccum, q, 0);
    let colour = accum.rgb / max(accum.a, 1e-5);
    // Blended `src_alpha, one_minus_src_alpha`: colour over the opaque frame
    // by (1 - revealage), the frame showing through by revealage.
    return vec4<f32>(colour, 1.0 - reveal);
}
