// Orthoplane slices through a `.tomo.pto` brick: the tomographer's view.
//
// One draw per (visible tile, axis): the vertex stage builds the tile's
// rectangle where the slice plane crosses it, the fragment samples the brick's
// 3-D texture and maps the value through a 256-entry transfer-function LUT
// (group 1). The slice position travels in the shared uniform block's spare
// fields, the way every chunk shader travels its anchor:
//
//   u.meshAnchor.xyz      tile world lo (scene-anchor relative)
//   u.chunkRot[0].xyz     tile world extent
//   u.chunkRot[1].xyz     voxel world size (anisotropic steps are expected)
//   u.chunkRot[2].xyz     the three slice positions, in world space
//   u.chunkRange.xy       value lo, value span (the brick stores 0..1)
//   u.chunkRange.z        opacity gain
//   u.chunkRange.w        axis 0/1/2, +3 for a MIP (max over the tile depth)
//
// A MIP slab is ChimeraX's lesson in miniature: tomographers navigate by
// slices, and a slice through ice with one faint filament in it needs the max
// over some depth to show the filament at all. Eight samples along the tile's
// axis is the whole cost.
//
// Prefixed with `shading.wgsl` for the uniform block and `clipped()`; the
// section planes cut slices like they cut everything else.

const MIP_STEPS = 8;
const AXES = vec3<u32>(0u, 1u, 2u);

struct SliceOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) world : vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> SliceOut {
    let packed = u.chunkRange.w;
    let cross_on = packed >= 8.0;
    let level1 = packed - select(0.0, 8.0, cross_on);
    let mip = level1 >= 3.0;
    let axis = u32(level1 - select(0.0, 3.0, mip) + 0.5) % 3u;
    let lo = u.meshAnchor.xyz;
    let hi = lo + u.chunkRot[0].xyz;
    // Where this slice crosses the tile on its axis; the MIP modes take the
    // tile's centre so the quad still covers the whole face.
    var s = u.chunkRot[2][axis];
    if (mip) {
        s = mix(lo[axis], hi[axis], 0.5);
    }
    s = clamp(s, lo[axis], hi[axis]);
    let corner = vec2<f32>(
        select(-1.0, 1.0, vi == 1u || vi == 2u || vi == 4u),
        select(-1.0, 1.0, vi >= 2u && vi != 3u),
    );
    // **The reslice tilt**: the oblique plane through the
    // slice position, sheared from the axis-aligned one by pitch/yaw
    // (radians, riding chunkRot[0].w / [1].w). Zero tilt reproduces the
    // axis-aligned quad exactly (``tan(0) = 0``), and the fragment's own
    // ``(p - lo) / extent`` sampling handles any point in the tile's box.
    // The basis is built from select()s -- dynamic-index writes into a
    // vector are the one construct here a compiler may lower surprisingly.
    let pitch = u.chunkRot[0].w;
    let yaw = u.chunkRot[1].w;
    let a0 = (axis + 1u) % 3u;
    let a1 = (axis + 2u) % 3u;
    let u0 = vec3<f32>(f32(a0 == 0u), f32(a0 == 1u), f32(a0 == 2u));
    let v0 = vec3<f32>(f32(a1 == 0u), f32(a1 == 1u), f32(a1 == 2u));
    let n0 = vec3<f32>(f32(axis == 0u), f32(axis == 1u), f32(axis == 2u));
    let n_tilt = normalize(n0 + u0 * tan(pitch) + v0 * tan(yaw));
    // Orthonormal in-plane basis from the tilted normal.
    let u_dir = normalize(cross(v0, n_tilt));
    let v_dir = cross(n_tilt, u_dir);
    let centre = select((lo + hi) * 0.5, vec3<f32>(s), AXES == vec3<u32>(axis));
    let eu = u.chunkRot[0][a0] * 0.5;
    let ev = u.chunkRot[0][a1] * 0.5;
    var p = centre + u_dir * (corner.x * eu) + v_dir * (corner.y * ev);
    var out : SliceOut;
    out.world = p;
    out.clip = u.mvp * vec4<f32>(p, 1.0);
    return out;
}

@group(1) @binding(0) var brick : texture_3d<f32>;
@group(1) @binding(1) var brickSampler : sampler;
@group(1) @binding(2) var lut : texture_2d<f32>;
@group(1) @binding(3) var lutSampler : sampler;

@fragment
fn fs_main(in : SliceOut) -> @location(0) vec4<f32> {
    let lo = u.meshAnchor.xyz;
    let extent = u.chunkRot[0].xyz;
    let uvw = clamp((in.world - lo) / max(extent, vec3<f32>(1e-9)), vec3<f32>(0.0), vec3<f32>(1.0));
    // chunkRange.w packs three flags: axis (0/1/2), +3 for a MIP slab,
    // +8 for the crosshair (PRD-126 WP6, Vaa3D's slice marker).
    let packed = u.chunkRange.w;
    let cross_on = packed >= 8.0;
    let level1 = packed - select(0.0, 8.0, cross_on);
    let mip = level1 >= 3.0;
    let axis = u32(level1 - select(0.0, 3.0, mip) + 0.5) % 3u;

    // The value at this pixel: one sample, or the max over a MIP slab.
    var t = textureSampleLevel(brick, brickSampler, uvw, 0.0).r;
    if (mip) {
        for (var k = 1u; k < MIP_STEPS; k = k + 1u) {
            // Not `slab[axis] = ..`: Direct3D's compiler refuses to write one
            // component of a vector by a variable index in a loop.
            let slab = select(uvw, vec3<f32>((f32(k) + 0.5) / f32(MIP_STEPS)),
                              AXES == vec3<u32>(axis));
            let s = textureSampleLevel(brick, brickSampler, slab, 0.0).r;
            t = max(t, s);
        }
    }

    if (packed >= 100.0) {
        // Debug: visualise the uniform values as RGB
        let r = (u.chunkRot[2][0] - u.meshAnchor.x) / max(u.chunkRot[0].x, 1.0);
        let g = (u.chunkRot[2][1] - u.meshAnchor.y) / max(u.chunkRot[0].y, 1.0);
        let b = u.chunkRange.w / 10.0;
        return vec4<f32>(clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0);
    }
    let colour = textureSampleLevel(lut, lutSampler,
                                    vec2<f32>(clamp(t, 0.0, 1.0), 0.5), 0.0);
    if (colour.a * u.chunkRange.z <= 0.002 && !cross_on) {
        discard;
    }
    // Gamma (Vaa3D's brightness slider: exponent directly,
    // <1 brightens mid-tones) rides chunkRot[2].w on the slice path — the
    // ray path applies it in the composite pass instead.
    let gamma = max(u.chunkRot[2].w, 0.1);
    var shaded = pow(colour.rgb, vec3<f32>(gamma));
    var alpha = colour.a * u.chunkRange.z;
    // The crosshair (Vaa3D's slice marker): thin lines where the *other*
    // two orthoplanes cross this slice -- the uniforms already travel (the
    // three positions ride chunkRot[2].xyz), so this costs a comparison and
    // moves with the planes for free, no geometry and no rebuild.
    if (cross_on) {
        let a0 = (axis + 1u) % 3u;
        let a1 = (axis + 2u) % 3u;
        let w0 = fwidth(in.world[a0]) * 1.5 + 1e-9;
        let w1 = fwidth(in.world[a1]) * 1.5 + 1e-9;
        let hit0 = abs(in.world[a0] - u.chunkRot[2][a0]) < w0;
        let hit1 = abs(in.world[a1] - u.chunkRot[2][a1]) < w1;
        if (hit0 || hit1) {
            shaded = vec3<f32>(1.0, 0.9, 0.2);
            alpha = max(alpha, 0.9);
        }
    }
    if (alpha <= 0.002) {
        discard;
    }
    // The section planes: tested in view space, like every other fragment.
    let viewPos = (u.view * vec4<f32>(in.world, 1.0)).xyz;
    if (clipped(viewPos)) {
        discard;
    }
    return vec4<f32>(shaded, alpha);
}
