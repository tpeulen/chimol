// The ray tracer, as a compute shader.
//
// One invocation per *output* pixel, looping over its supersamples inside, so
// there is no atomic accumulation and no second resolve pass. Each ray walks
// *through* the scene rather than stopping at the first surface: every hit
// contributes its alpha and the remainder is passed along, so a translucent
// surface shows what is behind it.
//
// The shading is PyMOL's, transcribed from `layer1/Ray.cpp` and unchanged from
// the CPU tracer this replaces -- including the part that was missing for a
// long time. PyMOL's brightness has **two** diffuse terms:
//
//   bright = ambient
//          + ((1-direct_shade) + direct_shade*lit) * direct * direct_cmp
//          + lreflect * reflect_cmp
//
// `direct_cmp` is `pow(surfnormal[2], power)` -- the normal's z in camera space,
// so `direct` is a **headlight**: a surface facing the viewer is lit whatever
// the lamps are doing. Without it the ceiling is ambient + diffuse = 0.59 and
// only where a lamp faces the surface squarely, against PyMOL's 0.14 + 0.45 +
// 0.45 clamped to 1, which is why a traced image used to come out far darker
// than the viewport it was meant to reproduce.

// Specialisation (PRD-128, the tracer's base cost): the host prepends
//
//   const FEAT_AO: bool = ...;    ambient-occlusion rays
//   const FEAT_LENS: bool = ...;  thin lens / several lens rays per sample
//   const FEAT_ORTHO: bool = ...; orthographic rays
//   const FEAT_CLIP: bool = ...;  section planes
//   const FEAT_JITTER: bool = ...; a sub-pixel offset of every sample
//                                  (`lens_u.w`, two unorm16: the progressive
//                                  viewport trace's per-frame jitter)
//
// and compiles one pipeline per combination, so a trace with an option off
// does not carry its code: the compiler drops the branches (and the register
// pressure they cost) instead of testing a uniform flag at run time.

struct TraceInfo {
    origin: vec3<f32>,
    fov: f32,
    forward: vec3<f32>,
    ssaa: u32,
    up: vec3<f32>,
    max_layers: u32,
    background: vec3<f32>,
    ambient: f32,

    width: u32,
    height: u32,
    diffuse: f32,
    specular: f32,

    shininess: f32,
    direct_specular: f32,
    direct_specular_power: f32,
    reflect_power: f32,

    direct: f32,
    direct_power: f32,
    legacy: f32,
    shadow_fudge: f32,

    shadow_enabled: u32,
    depth_cue_enabled: u32,
    shadow_decay_factor: f32,
    shadow_decay_range: f32,

    fog_start: f32,
    fog_intensity: f32,
    fog_front: f32,
    fog_inv_range: f32,

    // 1: a translucent object contributes one layer to a ray and casts no
    // shadow (a veil); 2: every layer composites and everything shadows.
    transparency_mode: u32,
    // PRD-128 WP13/WP9: the section planes (world space, keep n.x + d >= 0),
    // how many are live, and whether a cut is capped.
    clip_count: u32,
    clip_caps: u32,
    pad2: u32,
    clip: array<vec4<f32>, 6>,
    // PRD-128 WP13: x the ambient-occlusion reach, y the orthographic half
    // height (0: perspective), z the lens aperture radius (0: pinhole), w the
    // focal distance along the view direction.
    lens: vec4<f32>,
    // x AO rays per hit, y depth-of-field rays per sample, z a seed, w the
    // sub-pixel jitter as two unorm16 (x low, y high; 0.5 is the centre).
    lens_u: vec4<u32>,
};

// A small integer hash (PCG-style) and two uniform numbers from it: the AO
// directions and the lens samples are decorrelated per pixel and per sample.
fn hash_u32(x: u32) -> u32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

fn rand2(seed: u32) -> vec2<f32> {
    let a = hash_u32(seed);
    let b = hash_u32(a ^ 0x9E3779B9u);
    return vec2<f32>(f32(a) / 4294967295.0, f32(b) / 4294967295.0);
}

// How much of the sky a point sees: `lens_u.x` cosine-weighted rays over the
// hemisphere about its normal, each asking whether anything lies within
// `lens.x`. 1 is open, 0 buried.
fn ambient_visibility(point: vec3<f32>, normal: vec3<f32>, prim: i32, seed: u32) -> f32 {
    let n_rays = trace.lens_u.x;
    if (!FEAT_AO || n_rays == 0u || trace.lens.x <= 0.0) {
        return 1.0;
    }
    var t1 = cross(normal, vec3<f32>(0.0, 0.0, 1.0));
    if (dot(t1, t1) < 1e-6) {
        t1 = cross(normal, vec3<f32>(0.0, 1.0, 0.0));
    }
    t1 = normalize(t1);
    let t2 = cross(normal, t1);
    var open = 0.0;
    for (var k = 0u; k < n_rays; k = k + 1u) {
        let r = rand2(seed * 977u + k * 7919u);
        // Cosine-weighted: a uniform disc lifted onto the hemisphere.
        let rad = sqrt(r.x);
        let phi = 6.2831853 * r.y;
        let d = normalize(t1 * (rad * cos(phi)) + t2 * (rad * sin(phi))
                          + normal * sqrt(max(1.0 - r.x, 0.0)));
        let start = point + normal * trace.shadow_fudge;
        let limit = min(trace.lens.x, kept_span(start, d).y);
        let h = closest_hit(start, d, 1.0e-6, limit, prim);
        if (h.prim < 0) {
            open = open + 1.0;
        }
    }
    return open / f32(n_rays);
}

// Where a ray is inside the kept side of every section plane: from `x`
// (entry; 0 when it starts there) to `y` (exit), and the plane it enters
// through in `z` (-1: none). `x > y` when the planes leave it nothing. The
// kept region is an intersection of half-spaces, so along a ray it is one
// interval -- a cut is a clamp of the hit search, not a test per hit.
fn kept_span(origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    var t_in = 0.0;
    var t_out = 3.0e38;
    var plane = -1.0;
    if (!FEAT_CLIP) {
        return vec3<f32>(t_in, t_out, plane);
    }
    for (var i = 0u; i < min(trace.clip_count, 6u); i = i + 1u) {
        let pl = trace.clip[i];
        let a = dot(origin, pl.xyz) + pl.w;
        let b = dot(dir, pl.xyz);
        if (a < 0.0) {
            if (b <= 0.0) {
                return vec3<f32>(1.0, 0.0, -1.0);
            }
            let t = -a / b;
            if (t > t_in) {
                t_in = t;
                plane = f32(i);
            }
        } else if (b < 0.0) {
            t_out = min(t_out, -a / b);
        }
    }
    return vec3<f32>(t_in, t_out, plane);
}

// xyz = colour, w = alpha -- one per **primitive**, in the tree's index
// space: the spheres first, then the triangles at `n_spheres + tri`. One
// buffer for both kinds, because this stage may bind eight storage buffers
// on WebGPU's baseline device and the prelude already holds four.
@group(0) @binding(6) var<storage, read> colors: array<vec4<f32>>;
// Three consecutive entries per triangle, matching `tri_verts`.
@group(0) @binding(7) var<storage, read> tri_normal: array<vec4<f32>>;
struct LightArray {
    dirs: array<vec4<f32>, 16>,
};
// xyz = unit direction toward the light (uniform buffer to keep storage buffers <= 8).
@group(0) @binding(8) var<uniform> lights: LightArray;
@group(0) @binding(9) var<uniform> trace: TraceInfo;
// Four floats per pixel: RGB, then 1 if anything was hit at all.
@group(0) @binding(10) var<storage, read_write> pixels: array<f32>;

// How much of one light reaches a point: 1 fully lit, 0 fully shadowed.
//
// The occluder taken is the **nearest** one. PyMOL does the same, and only when
// the decay is on -- `nearest_shadow = (shadow_decay != _0)` in `layer1/Ray.cpp`
// -- because the decay is a function of how far the occluder is, so any other
// occluder answers a different question.
fn shadow_factor(point: vec3<f32>, light: vec3<f32>, skip: i32) -> f32 {
    // What a section plane cut away casts no shadow.
    let t_limit = kept_span(point, light).y;
    var hit = closest_hit(point, light, 1.0e-6, t_limit, skip);
    if (trace.transparency_mode == 1u) {
        // A veil casts no shadow: step past translucent occluders (an
        // accessible volume's shell *and* the crumbs inside it -- which
        // otherwise pepper the shell with dots) until something solid, or
        // nothing, is found. Bounded, so a ray through a stack of veils
        // cannot loop for ever.
        var t_min = 1.0e-6;
        for (var step = 0u; step < 16u; step = step + 1u) {
            if (hit.prim < 0 || prim_alpha(hit.prim) >= 0.999) {
                break;
            }
            t_min = hit.t + 1.0e-4;
            hit = closest_hit(point, light, t_min, t_limit, -1);
        }
    }
    if (hit.prim < 0) {
        return 1.0;
    }
    if (trace.shadow_decay_factor > 0.0) {
        let d = hit.t - trace.shadow_decay_range;
        if (d <= 0.0) {
            return 1.0;
        }
        let occlusion = 1.0 - exp(-d * trace.shadow_decay_factor);
        return max(1.0 - occlusion, 0.0);
    }
    return 0.0;
}

struct Surface {
    normal: vec3<f32>,
    color: vec3<f32>,
    // Which scene object the primitive belongs to (see `unpack_alpha`).
    group: i32,
    alpha: f32,
};

// The colour buffer's w lane is `alpha + 2 * group`: the object's index in
// the twos, the opacity in the fraction below. Two facts in one lane because
// the tracer binds the eight storage buffers a baseline device allows.
fn unpack_group(w: f32) -> i32 {
    return i32(floor(w * 0.5));
}

fn unpack_alpha(w: f32) -> f32 {
    return w - 2.0 * floor(w * 0.5);
}

fn prim_alpha(prim: i32) -> f32 {
    return unpack_alpha(colors[u32(prim)].w);
}

fn surface_at(prim: i32, point: vec3<f32>) -> Surface {
    var out: Surface;
    let p = u32(prim);
    out.group = unpack_group(colors[p].w);
    if (p < scene.n_spheres) {
        out.normal = normalize(point - spheres[p].xyz);
        out.color = colors[p].xyz;
        out.alpha = unpack_alpha(colors[p].w);
        return out;
    }
    let tri = p - scene.n_spheres;
    let base = tri * 3u;
    let v0 = tri_verts[base].xyz;
    let v1 = tri_verts[base + 1u].xyz;
    let v2 = tri_verts[base + 2u].xyz;
    // Barycentric coordinates of the hit, so the vertex normals interpolate.
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let rel = point - v0;
    let d00 = dot(e1, e1);
    let d01 = dot(e1, e2);
    let d11 = dot(e2, e2);
    let d20 = dot(rel, e1);
    let d21 = dot(rel, e2);
    let denom = d00 * d11 - d01 * d01;
    var u = 0.0;
    var v = 0.0;
    if (abs(denom) > 1.0e-12) {
        u = (d11 * d20 - d01 * d21) / denom;
        v = (d00 * d21 - d01 * d20) / denom;
    }
    let w = 1.0 - u - v;
    let n = w * tri_normal[base].xyz
          + u * tri_normal[base + 1u].xyz
          + v * tri_normal[base + 2u].xyz;
    let length_n = length(n);
    out.normal = select(n / length_n, vec3<f32>(0.0, 0.0, 1.0), length_n < 1.0e-9);
    out.color = colors[p].xyz;
    out.alpha = unpack_alpha(colors[p].w);
    return out;
}

fn shade(prim: i32, point: vec3<f32>, distance: f32, surface: Surface,
         spec_per_light: f32, cap: bool, view: vec3<f32>, ao: f32) -> vec3<f32> {
    let normal = surface.normal;

    var reflect_sum = 0.0;
    var spec_sum = 0.0;
    for (var li = 0u; li < scene.n_lights; li = li + 1u) {
        let light = lights.dirs[li].xyz;
        var lit = 1.0;
        // A cap lies on the cut, facing the cut side: a light there reaches
        // it through nothing (the cut-away part casts no shadow), and a light
        // on the kept side is behind it. Either way no shadow ray can change
        // it, so none is cast.
        if (trace.shadow_enabled != 0u && !cap) {
            lit = shadow_factor(point + light * trace.shadow_fudge, light, prim);
        }
        let n_dot_l = clamp(dot(normal, light), 0.0, 1.0);
        if (lit > 0.0 && n_dot_l > 0.0) {
            reflect_sum = reflect_sum + lit * pow(n_dot_l, trace.reflect_power);
            let half_vector = light + view;
            let half_length = length(half_vector);
            if (half_length > 1.0e-9) {
                let n_dot_h = clamp(dot(normal, half_vector / half_length), 0.0, 1.0);
                spec_sum = spec_sum + lit * pow(n_dot_h, trace.shininess);
            }
        }
    }
    let reflect_norm = reflect_sum / f32(max(scene.n_lights, 1u));

    let n_dot_v = clamp(dot(normal, view), 0.0, 1.0);
    let direct_cmp = pow(n_dot_v, trace.direct_specular_power);

    // The ambient and headlight terms are the sky's light: what `ao` (the
    // hemisphere visibility, WP13) leaves of it.
    var bright = (trace.ambient
        + trace.direct * pow(n_dot_v, trace.direct_power)) * ao
        + trace.diffuse * reflect_norm;
    if (trace.legacy > 0.0) {
        let n_dot_l0 = max(dot(normal, lights.dirs[0].xyz), 0.0);
        let legacy_bright = trace.ambient + trace.diffuse * n_dot_l0;
        bright = bright * (1.0 - trace.legacy) + legacy_bright * trace.legacy;
    }
    bright = clamp(bright, 0.0, 1.0);

    let excess = clamp(
        trace.direct_specular * direct_cmp
        + trace.specular * spec_sum * spec_per_light,
        0.0, 1.0,
    );

    var colour = surface.color * bright + vec3<f32>(excess);
    if (trace.depth_cue_enabled != 0u && trace.fog_inv_range > 0.0) {
        let nd = (distance - trace.fog_front) * trace.fog_inv_range;
        if (nd > trace.fog_start) {
            let fade = min((nd - trace.fog_start) / (1.0 - trace.fog_start)
                           * trace.fog_intensity, 1.0);
            if (fade > 0.0) {
                colour = mix(colour, trace.background, fade);
            }
        }
    }
    return colour;
}

// Whether `hit` is a sphere the ray entered before `t_enter`: one a section
// plane cut open in front.
fn sphere_cut(hit: Hit, origin: vec3<f32>, dir: vec3<f32>, t_enter: f32) -> bool {
    let p = u32(hit.prim);
    if (p >= scene.n_spheres) {
        return false;
    }
    let s = spheres[p];
    let tc = dot(s.xyz - origin, dir);
    let off = origin + dir * tc - s.xyz;
    let h2 = s.w * s.w - dot(off, off);
    return h2 >= 0.0 && tc - sqrt(h2) < t_enter;
}

// Which primitive, if any, holds the point where a ray enters the kept side
// through a section plane (`t_enter`), given the first hit past it. A
// sphere holds it when its entry root is before the plane: walking the hits
// finds it at its exit, possibly behind the fronts of overlapping atoms that
// start past the plane (the first-hit rule alone drew those fronts as dark
// crescents on the caps). A triangle cannot say where its solid began, so a
// back face first is taken as inside and a front face first as outside.
fn cap_owner(origin: vec3<f32>, dir: vec3<f32>, t_enter: f32, t_limit: f32, first: Hit) -> i32 {
    var hit = first;
    for (var step = 0u; step < 8u; step = step + 1u) {
        if (hit.prim < 0) {
            return -1;
        }
        let p = u32(hit.prim);
        if (p < scene.n_spheres) {
            let s = spheres[p];
            let tc = dot(s.xyz - origin, dir);
            let off = origin + dir * tc - s.xyz;
            let h2 = s.w * s.w - dot(off, off);
            if (h2 >= 0.0 && tc - sqrt(h2) < t_enter) {
                return hit.prim;
            }
        } else {
            let point = origin + dir * hit.t;
            if (dot(surface_at(hit.prim, point).normal, dir) > 0.0) {
                return hit.prim;
            }
            return -1;
        }
        hit = closest_hit(origin, dir, hit.t + 1.0e-4, t_limit, -1);
    }
    return -1;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixel = gid.x + gid.y * 4194240u;  // rows of 65535 workgroups of 64
    if (pixel >= scene.work_items) {
        return;
    }
    let px = pixel % trace.width;
    let py = pixel / trace.width;

    // The camera basis is re-orthogonalised here, not on the host, so a `up`
    // that is not exactly perpendicular to `forward` cannot skew the frame.
    var right = cross(trace.forward, trace.up);
    let right_length = length(right);
    right = select(right / right_length, vec3<f32>(1.0, 0.0, 0.0),
                   right_length < 1.0e-9);
    let up = normalize(cross(right, trace.forward));

    let ssaa = max(trace.ssaa, 1u);
    let rw = trace.width * ssaa;
    let rh = trace.height * ssaa;
    let half_h = tan(trace.fov * 0.5);
    let half_w = half_h * f32(rw) / f32(max(rh, 1u));
    let spec_per_light = 1.0 / pow(f32(max(scene.n_lights - 1u, 1u)), 0.6);

    var total = vec3<f32>(0.0);
    var samples = 0.0;
    var any_hit = false;
    var opacity = 0.0;
    let lens_rays = select(1u, max(trace.lens_u.y, 1u), FEAT_LENS);
    let ortho = FEAT_ORTHO && trace.lens.y > 0.0;
    let half_ho = trace.lens.y;
    let half_wo = half_ho * f32(rw) / f32(max(rh, 1u));

    for (var sy = 0u; sy < ssaa; sy = sy + 1u) {
      for (var sx = 0u; sx < ssaa; sx = sx + 1u) {
        for (var lr = 0u; lr < lens_rays; lr = lr + 1u) {
            let sub_x = px * ssaa + sx;
            let sub_y = py * ssaa + sy;
            var sample_seed = 0u;
            if (FEAT_AO || FEAT_LENS) {
                sample_seed = hash_u32(pixel * 131u + (sy * ssaa + sx) * 17u + lr * 7u
                                       + trace.lens_u.z);
            }
            // Sample centres across the full width: `(i + 0.5) / n`. This was
            // `/ (n - 1)`, which stretched the image by n / (n - 1) about a
            // point half a pixel off centre, so the traced picture sat up to
            // half a pixel up and left of the raster one (PRD-128 WP18: the
            // stick coverage comparison found it).
            var jit = vec2<f32>(0.5, 0.5);
            if (FEAT_JITTER) {
                jit = vec2<f32>(f32(trace.lens_u.w & 0xFFFFu),
                                f32(trace.lens_u.w >> 16u)) / 65535.0;
            }
            let u = (f32(sub_x) + jit.x) / f32(max(rw, 1u)) - 0.5;
            let v = 0.5 - (f32(sub_y) + jit.y) / f32(max(rh, 1u));
            var dir = trace.forward
                + right * (u * 2.0 * half_w)
                + up * (v * 2.0 * half_h);
            let dir_length = length(dir);
            dir = select(dir / dir_length, trace.forward, dir_length < 1.0e-9);
            var ro = trace.origin;
            if (ortho) {
                // PRD-128 WP13: an orthographic camera -- parallel rays from the
                // image plane, framed like the rasteriser's (half height
                // distance * tan(fov / 2)).
                ro = trace.origin + right * (u * 2.0 * half_wo) + up * (v * 2.0 * half_ho);
                dir = trace.forward;
            } else if (FEAT_LENS && trace.lens.z > 0.0) {
                // A thin lens: the ray leaves a point of the aperture and
                // passes through where the pinhole ray meets the focal plane.
                let focus = trace.origin + dir * (trace.lens.w / max(dot(dir, trace.forward), 1e-6));
                let r = rand2(sample_seed);
                let rad = trace.lens.z * sqrt(r.x);
                let phi = 6.2831853 * r.y;
                ro = trace.origin + right * (rad * cos(phi)) + up * (rad * sin(phi));
                dir = normalize(focus - ro);
            }
            let view_dir = -dir;

            var accumulated = vec3<f32>(0.0);
            var transmitted = 1.0;
            var t_min = 1.0e-6;
            var hit_here = false;
            // The section planes clamp the search to the kept stretch of the
            // ray (PRD-128 WP13: the tracer was never cut).
            let kept = kept_span(ro, dir);
            t_min = max(t_min, kept.x);
            let t_limit = kept.y;
            var first_layer = true;
            // The translucent object this ray last passed through. Under
            // `transparency_mode 1` its further layers -- the far side of
            // the shell, whatever is inside it -- are stepped past, so a
            // veil is one veil; the rasteriser's depth pre-pass, in a ray.
            var veiled: array<i32, 8>;
            var n_veiled = 0u;
            var skipped = 0u;
            // No `continue` in this loop: the software adapter of Windows (seen on Server 2022
            // and 2025, builds 20348 and 26100) then draws wrong colours, and says nothing.
            for (var layer = 0u; layer < trace.max_layers + skipped; layer = layer + 1u) {
                if (t_min > t_limit) {
                    break;
                }
                let hit = closest_hit(ro, dir, t_min, t_limit, -1);
                if (hit.prim < 0) {
                    break;
                }
                var point = ro + dir * hit.t;
                var surface = surface_at(hit.prim, point);
                var depth = hit.t;
                var is_cap = false;
                // The cap: where the ray enters the kept side through a
                // plane *inside* a primitive, the plane cut it, and the cut is
                // drawn solid at the plane, in that primitive's colour, facing
                // the camera (as the rasteriser's caps are, PRD-128 WP9).
                // Uncapped, a cut sphere is open: the rasteriser draws no
                // part of an impostor whose front was cut, so neither does
                // the tracer (its inside would otherwise show).
                var passed = FEAT_CLIP && kept.z >= 0.0 && trace.clip_caps == 0u
                             && sphere_cut(hit, ro, dir, kept.x) && skipped < 64u;
                if (!passed) {
                    if (FEAT_CLIP && first_layer && kept.z >= 0.0 && trace.clip_caps != 0u) {
                        let owner = cap_owner(ro, dir, kept.x, t_limit, hit);
                        if (owner >= 0) {
                            depth = kept.x;
                            point = ro + dir * depth;
                            surface = surface_at(owner, point);
                            surface.normal = -trace.clip[u32(kept.z)].xyz;
                            is_cap = true;
                        }
                    }
                    first_layer = false;
                    if (trace.transparency_mode == 1u && surface.alpha < 0.999) {
                        var already = false;
                        for (var k = 0u; k < n_veiled; k = k + 1u) {
                            if (veiled[k] == surface.group) {
                                already = true;
                            }
                        }
                        // Another layer of an object already veiling this ray:
                        // its far side, or the crumbs inside it.
                        passed = already && skipped < 64u;
                        if (!passed && n_veiled < 8u) {
                            veiled[n_veiled] = surface.group;
                            n_veiled = n_veiled + 1u;
                        }
                    }
                }
                if (passed) {
                    skipped = skipped + 1u;
                } else {
                    var ao = 1.0;
                    if (FEAT_AO && trace.lens_u.x > 0u && !is_cap) {
                        var n = surface.normal;
                        if (dot(n, dir) > 0.0) {
                            n = -n;
                        }
                        ao = ambient_visibility(point, n, hit.prim, sample_seed + layer * 101u);
                    }
                    let colour = shade(hit.prim, point, depth, surface, spec_per_light, is_cap,
                                       view_dir, ao);
                    let alpha = clamp(surface.alpha, 0.0, 1.0);
                    accumulated = accumulated + transmitted * alpha * colour;
                    hit_here = true;
                    transmitted = transmitted * (1.0 - alpha);
                    // Below ~1/255 the next layer cannot change a byte.
                    if (transmitted < 0.004) {
                        break;
                    }
                }
                // Step past this surface, or the next search finds it again.
                t_min = hit.t + 1.0e-4;
            }
            // A sample that hits nothing is background, and counts: this
            // averaged the hit samples only, so an edge pixel one sample of
            // which touched a stick was painted wholly in the stick's colour
            // -- every silhouette half a pixel fat and unsmoothed (PRD-128
            // WP18, against the raster's coverage).
            total = total + accumulated + transmitted * trace.background;
            samples = samples + 1.0;
            opacity = opacity + (1.0 - transmitted);
            if (hit_here) {
                any_hit = true;
            }
        }
      }
    }

    let base = pixel * 4u;
    if (any_hit) {
        let colour = total / samples;
        pixels[base] = colour.x;
        pixels[base + 1u] = colour.y;
        pixels[base + 2u] = colour.z;
        // The pixel's opacity (coverage times the surfaces' alpha), for an
        // RGBA image; never 0 where something was hit, which
        // is how the host tells a hit from the background.
        pixels[base + 3u] = max(opacity / samples, 1e-6);
    } else {
        pixels[base] = 0.0;
        pixels[base + 1u] = 0.0;
        pixels[base + 2u] = 0.0;
        pixels[base + 3u] = 0.0;
    }
}
