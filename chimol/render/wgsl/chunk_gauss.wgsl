// Parent levels of a `.chm.pto`: one **ellipsoid** per eight children.
//
// A leaf chunk holds atoms and draws them as sphere impostors. Every level
// above holds one anisotropic stand-in per eight children -- their mean and
// their moment-matched covariance -- and draws it the same way a sphere is
// drawn: ray-traced in the fragment stage, hard-edged, shaded by the same
// `shade()`. Only the primitive differs.
//
// It began as a **Gaussian splat**, blended, with the covariance projected the
// EWA way, and that is what "the gaussians look shit" was about. A soft,
// low-contrast blob beside a crisp shaded sphere does not read as the same
// structure at a different distance; it reads as fog rolling in. The level was
// not popping, it was changing material. An ellipsoid keeps the material and
// changes only the shape -- which is the whole claim of a level of detail.
//
// The row is 24 bytes (`CHUNK_GAUSS_ROW`):
//
//   offset 0   sint16x4    position delta xyz (w lane = occlusion, /32767)
//   offset 8   unorm8x4    rgba colour
//   offset 12  unorm16x4   sigma xyz in the chunk's [s_min, s_max], w opacity
//   offset 20  snorm8x4    orientation quaternion, xyzw
//
// Prefixed with `shading.wgsl` for the uniform block and `shade()`.

struct GaussIn {
    @location(0) dpos : vec4<i32>,   // sint16x4: xyz delta, w occlusion
    @location(1) colour : vec4<f32>, // unorm8x4
    @location(2) scale : vec4<f32>,  // unorm16x4: sigma xyz (normalised), w opacity
    @location(3) rot : vec4<f32>,    // snorm8x4 quaternion
};

struct VertexOut {
    @builtin(position) clip : vec4<f32>,
    // Constant per ellipsoid: flat, because interpolating what does not vary is
    // parameter traffic and this path is vertex-bound.
    @location(0) @interpolate(flat) colour     : vec4<f32>,
    @location(1) @interpolate(flat) centreView : vec3<f32>,
    @location(2) @interpolate(flat) opacity    : f32,
    @location(3) @interpolate(flat) occlusion  : f32,
    // The map that takes a view-space offset to the unit sphere, as three rows
    // (axis / sigma). A point is inside when the mapped offset has length <= 1,
    // which is what lets the fragment *intersect* this thing rather than fade it.
    @location(4) @interpolate(flat) axisX : vec3<f32>,
    @location(5) @interpolate(flat) axisY : vec3<f32>,
    @location(6) @interpolate(flat) axisZ : vec3<f32>,
    @location(7) cornerView : vec3<f32>,
    // The chunk's handover (share, dither start): see `chunk_impostor.wgsl`.
    @location(8) @interpolate(flat) fade : vec2<f32>,
};

//: How far out the stand-in reaches, in standard deviations. A cell filled
//: uniformly has sigma ~ h/3.5, so a touch under two sigma covers it without
//: spilling into its neighbours.
const REACH : f32 = 1.9;

//: Slack on the quad, and the off-axis widening the sphere impostor uses for
//: the same reason (see `chunk_impostor.wgsl`).
const QUAD_GROWTH : f32 = 1.05;

//: The smallest an ellipsoid may be drawn, in pixels of radius. Below about
//: half a pixel a lattice of them aliases into moire -- the woven texture a
//: coarse level had -- so they are held at a pixel and their opacity is cut by
//: the same ratio (the 2D Mip filter of Mip-Splatting, arXiv:2311.16493, in the
//: only form a hard primitive can take it).
const MIN_RADIUS_PX : f32 = 0.5;

//: The sphere that bounds an ellipsoid of these sigmas.
fn reach_of(sigma : vec3<f32>) -> f32 {
    return max(sigma.x, max(sigma.y, sigma.z));
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertexIndex : u32,
    inst: GaussIn,
) -> VertexOut {
    return gauss_vertex(vertexIndex, vec4<f32>(inst.dpos), inst.colour, inst.scale, inst.rot,
                        u.meshAnchor, u.chunkRange,
                        u.chunkRot[0].xyz, u.chunkRot[1].xyz, u.chunkRot[2].xyz);
}

// ---- the pooled draw: see `chunk_impostor.wgsl` ---------------

@group(1) @binding(0) var<storage, read> pool : array<u32>;
@group(1) @binding(1) var<storage, read> chunks : array<ChunkEntry>;
@group(1) @binding(2) var<storage, read> ids : array<u32>;

//: snorm8 by hand: -128 maps to -1 as -127 does, as the vertex format does.
fn snorm8x4_of(w : u32) -> vec4<f32> {
    let v = vec4<f32>(f32(bitcast<i32>(w << 24u) >> 24u), f32(bitcast<i32>(w << 16u) >> 24u),
                      f32(bitcast<i32>(w << 8u) >> 24u), f32(bitcast<i32>(w) >> 24u));
    return max(v / 127.0, vec4<f32>(-1.0));
}

@vertex
fn vs_pool(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) instanceIndex : u32,
) -> VertexOut {
    let id = ids[bitcast<u32>(u.meshAnchor.x) + instanceIndex / POOL_CLUSTER_ROWS];
    let e = chunks[id >> 10u];
    let row = (id & 1023u) * POOL_CLUSTER_ROWS + instanceIndex % POOL_CLUSTER_ROWS;
    if (row >= e.info.y) {
        var out : VertexOut;
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    // Twenty-four bytes a row: six words.
    let w = (e.info.x * POOL_UNIT_ROWS + row) * 6u;
    let w0 = pool[w];
    let w1 = pool[w + 1u];
    let w3 = pool[w + 3u];
    let w4 = pool[w + 4u];
    let dpos = vec4<f32>(f32(lo_i16(w0)), f32(hi_i16(w0)), f32(lo_i16(w1)), f32(hi_i16(w1)));
    let scale = vec4<f32>(f32(w3 & 65535u), f32(w3 >> 16u),
                          f32(w4 & 65535u), f32(w4 >> 16u)) / 65535.0;
    return gauss_vertex(vertexIndex, dpos, unorm8x4_of(pool[w + 2u]), scale,
                        snorm8x4_of(pool[w + 5u]),
                        e.anchor, e.range, e.rot0.xyz, e.rot1.xyz, e.rot2.xyz);
}

fn gauss_vertex(
    vertexIndex : u32,
    dpos : vec4<f32>,
    colour : vec4<f32>,
    scale_in : vec4<f32>,
    rot_in : vec4<f32>,
    anchor : vec4<f32>,
    range : vec4<f32>,
    r0 : vec3<f32>, r1 : vec3<f32>, r2 : vec3<f32>,
) -> VertexOut {
    // (0,1,2) and (0,2,3): the pair of triangles that tiles the square.
    let corner = vec2<f32>(
        select(-1.0, 1.0, vertexIndex == 1u || vertexIndex == 2u || vertexIndex == 4u),
        select(-1.0, 1.0, vertexIndex >= 2u && vertexIndex != 3u),
    );

    let centre = anchor.xyz + placed_by(r0, r1, r2, dpos.xyz * anchor.w);
    let centreView = (u.view * vec4<f32>(centre, 1.0)).xyz;

    var sigma = (range.x + scale_in.xyz * range.y) * REACH;
    let q = normalize(rot_in);
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
        vec3<f32>(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
        vec3<f32>(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)),
    );
    let camera = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    let axes = camera * rotation;          // principal axes, in view space

    // The pixel floor, and the opacity that pays for it.
    let focal = max(u.flags.z, 1e-6);
    // **At or behind the eye there is no splat.** See `chunk_impostor.wgsl`:
    // clamping the depth to a small positive number for something *behind* the
    // camera makes `axis = length / depth` enormous and the quad with it, so
    // geometry that is not in the frame paints all over it.
    let eye_depth = -centreView.z;
    let depth = max(eye_depth, 1e-4);
    let floor_world = MIN_RADIUS_PX * depth / focal;
    let widened = max(sigma, vec3<f32>(floor_world));
    let compensation = clamp(
        (sigma.x * sigma.y * sigma.z) / (widened.x * widened.y * widened.z), 0.0, 1.0);
    sigma = widened;

    var out : VertexOut;
    if (eye_depth <= 0.0) {
        out.clip       = vec4<f32>(0.0, 0.0, 2.0, 1.0);   // outside clip
        out.colour     = vec4<f32>(0.0);
        out.centreView = centreView;
        out.cornerView = centreView;
        out.axisX = vec3<f32>(1.0, 0.0, 0.0);
        out.axisY = vec3<f32>(0.0, 1.0, 0.0);
        out.axisZ = vec3<f32>(0.0, 0.0, 1.0);
        out.opacity = 0.0;
        out.fade = range.zw;
        return out;
    }
    out.axisX = axes[0] / sigma.x;
    out.axisY = axes[1] / sigma.y;
    out.axisZ = axes[2] / sigma.z;

    // A sphere of the largest axis bounds the ellipsoid, and is bounded the way
    // the atom impostor bounds its own: tight, with the off-axis widening.
    // One factor of `axis`, not two, plus the silhouette's own growth -- see
    // `chunk_impostor.wgsl`. Squaring it made an off-axis splat's quad
    // hundreds of times too large, and at that size the fragment maths goes
    // NaN and paints streaks.
    let reach = reach_of(sigma);
    let dist2 = dot(centreView, centreView);
    // Bounded for the same reason as the atom impostor: see that shader.
    let axis = min(length(centreView) / depth, 3.0);
    let widen = inverseSqrt(max(1.0 - reach * reach / max(dist2, 1e-8), 1e-4));
    // At the splat's near point, not its centre -- see `chunk_impostor.wgsl`.
    out.cornerView = centreView
        + vec3<f32>(corner * reach * QUAD_GROWTH * axis * widen, reach);
    out.clip = u.proj * vec4<f32>(out.cornerView, 1.0);
    out.colour = colour;
    out.fade = range.zw;
    out.centreView = centreView;
    // The chunk's share of the handover is **not** folded in here: it is
    // spent as coverage in the fragment stage (`dither_keep`). Multiplying it
    // into opacity meant a fading parent was blended over the children taking
    // it over, and a field of translucent ellipsoids over a solid surface is
    // the haze that made a handover look like fog.
    out.opacity = scale_in.w * compensation;
    out.occlusion = clamp(dpos.w * (1.0 / 32767.0), 0.0, 1.0);
    return out;
}

//: The ellipsoid, shaded, with no depth written -- a plain function because
//: WGSL will not let one entry point call another and two of them want this.
fn ellipsoid_colour(in: VertexOut) -> vec4<f32> {
    // The ray, taken into the ellipsoid's own frame, where it is a unit sphere.
    let dir = normalize(in.cornerView);
    let u3 = vec3<f32>(dot(in.axisX, dir), dot(in.axisY, dir), dot(in.axisZ, dir));
    let v3 = vec3<f32>(dot(in.axisX, in.centreView), dot(in.axisY, in.centreView),
                       dot(in.axisZ, in.centreView));
    let uu = dot(u3, u3);
    if (uu < 1e-12) {
        discard;
    }
    // From the ray's closest approach to the centre, not as
    // `uv*uv - uu*(vv - 1)`: for a stand-in a few thousand of its own radii
    // away that is a difference of two ~1e7 numbers for an answer near 1, and
    // the rim of every distant ellipsoid was float rounding -- the same fault
    // the sphere impostor had, found here when the pooled
    // container draw (WP4) shaded the same ellipsoids through a differently
    // compiled vertex stage and 0.5% of a far view's pixels flipped.
    let tc = dot(u3, v3) / uu;
    let off = v3 - u3 * tc;
    let rest = 1.0 - dot(off, off);
    if (rest < 0.0) {
        discard;
    }
    let root = sqrt(rest / uu);
    let t = tc - root;
    if (t <= 0.0) {
        discard;
    }
    let hit = dir * t;

    // The normal is the gradient of the quadratic form, carried back out of the
    // ellipsoid's frame. `u3 * t - v3`, formed without the cancellation.
    let local = -off - u3 * root;
    let normal = normalize(in.axisX * local.x + in.axisY * local.y + in.axisZ * local.z);

    var s : Surface;
    s.colour    = vec4<f32>(in.colour.rgb, 1.0);
    s.normal    = normal;
    if (clipped(hit)) {
        discard;
    }
    s.viewPos   = hit;
    s.occlusion = in.occlusion;
    return shade(s, true);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return ellipsoid_colour(in);
}

//: Fading: the same ellipsoid, on the pixels this chunk owns this frame.
//:
//: The ellipsoid keeps its own soft falloff -- that is what makes it a splat
//: rather than a disc -- and the *handover* is spent as coverage instead, so a
//: parent and the children replacing it never both put ink in one pixel.
@fragment
fn fs_fade(in: VertexOut) -> @location(0) vec4<f32> {
    if (!dither_keep_at(in.clip.xy, in.fade)) {
        discard;
    }
    let lit = ellipsoid_colour(in);
    return vec4<f32>(lit.rgb, lit.a * in.opacity);
}
