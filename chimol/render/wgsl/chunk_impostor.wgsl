// Chunked-impostor spheres: the `.chm.pto` 12-byte streaming row.
//
// One vertex buffer row per atom, read *straight off disk* — the bytes the
// container's chunk payload holds are the bytes this vertex stage consumes
// (zero-copy residency):
//
//   offset 0   sint16x4   position delta xyz, w = radius across [r_min, r_max]
//   offset 8   unorm8x4   rgba colour
//
// It was sixteen bytes. Two fields went, both measured dead over four
// containers: `local_id` was `arange(n)` written by one line of the builder,
// which `@builtin(instance_index)` already gives (and which counts from
// `firstInstance`, so it survives sub-chunk draws); and `occlusion` was the
// constant 1.0, zero entropy everywhere, 16 bits an atom for a feature no path
// populates. The radius moved into the lane occlusion had -- there is no
// `sint16x3`, so a bare xyz would have been padded straight back to eight
// bytes.
//
// Decoded against `u.meshAnchor` — anchor xyz + pos_scale in w — and
// `u.chunkRange` — x = r_min, y = r_scale/(r_max-r_min) — both fed per chunk
// from the container's `chm.index` object, exactly the `mesh.wgsl` sint16-delta
// pattern applied to the impostor path (PRD-102 increment 3, for `.chm.pto`).
//
// The fragment stage is byte-identical to `impostor.wgsl`'s: analytic
// ray-sphere intersection with `frag_depth`, so chunked spheres interpenetrate
// neighbours and depth-sort against every other representation.

struct ChunkIn {
    @location(0) dpos : vec4<i32>,   // sint16x4: xyz delta, w radius
    @location(1) colour : vec4<f32>, // unorm8x4, hardware-normalised
};

struct VertexOut {
    @builtin(position) clip  : vec4<f32>,
    // Everything but the corner is constant across the sphere's two triangles,
    // so it is `flat`: interpolating a value that does not vary is parameter
    // traffic for nothing, and this path is bound by its vertex stage --
    // measured by shrinking the quads to a quarter and losing only a sixth of
    // the frame.
    @location(0) @interpolate(flat) colour     : vec4<f32>,
    @location(1) @interpolate(flat) centreView : vec3<f32>,
    @location(2) @interpolate(flat) radiusView : f32,
    @location(3) cornerView  : vec3<f32>,
    @location(4) @interpolate(flat) occlusion  : f32,
    // The chunk's handover: share of the pixels and where its slice of the
    // hash range starts (`dither_keep_at`). From the uniform block on the
    // per-chunk path, from the chunk table on the pooled one.
    @location(5) @interpolate(flat) fade       : vec2<f32>,
};

//: Slack on the quad that carries the sphere, past what the geometry demands.
//:
//: The demand is not a constant. A screen-aligned quad at the sphere's own
//: depth under-covers in two ways: the silhouette of a sphere is slightly wider
//: than its radius (`d/sqrt(d^2 - r^2)`), and a sphere **off the view axis**
//: projects to an ellipse displaced outward, needing roughly `1/cos^2` of the
//: angle it sits at. A flat 1.5 pays for the worst case everywhere -- 2.25x the
//: fragments of a tight quad, measured at a quarter of the frame on a dense
//: view -- while a flat 1.05 clips every sphere near the edge of the frame,
//: which is 2,200 missing pixels scattered across a 320x320 test. So the factor
//: is computed per sphere below, and this is only the slack on top of it.
const QUAD_GROWTH : f32 = 1.02;


//: The largest `|c| / -c.z` a visible sphere can have. Inside a 45-degree
//: frustum it is about 1.2; a sphere only *partly* on screen reaches 1.81,
//: measured over 54 cameras. 3.0 is past anything
//: a visible sphere can reach and stops off-screen geometry from building a
//: quad big enough to lose float precision in the ray test.
const AXIS_MAX : f32 = 3.0;

struct FragOut {
    @location(0) colour : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vertexIndex : u32,
    inst: ChunkIn,
) -> VertexOut {
    return sphere_vertex(vertexIndex, vec4<f32>(inst.dpos), inst.colour,
                         u.meshAnchor, u.chunkRange,
                         u.chunkRot[0].xyz, u.chunkRot[1].xyz, u.chunkRot[2].xyz);
}

// ---- the pooled draw -------------------------------------------
//
// Every resident chunk's rows live in one pool buffer, every chunk's per-draw
// values in a table, and a compute pass (`gpu_cull.wgsl` `cs_chunk_*`) has
// written the surviving 64-row clusters' ids. One draw per pipeline then draws
// all of them: instance `i` is lane `i % 64` of the cluster at `ids[base + i/64]`.

@group(1) @binding(0) var<storage, read> pool : array<u32>;
@group(1) @binding(1) var<storage, read> chunks : array<ChunkEntry>;
@group(1) @binding(2) var<storage, read> ids : array<u32>;

@vertex
fn vs_pool(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) instanceIndex : u32,
) -> VertexOut {
    // The draw's first id rides in the otherwise unused `meshAnchor.x`.
    let id = ids[bitcast<u32>(u.meshAnchor.x) + instanceIndex / POOL_CLUSTER_ROWS];
    let e = chunks[id >> 10u];
    let row = (id & 1023u) * POOL_CLUSTER_ROWS + instanceIndex % POOL_CLUSTER_ROWS;
    if (row >= e.info.y) {
        var out : VertexOut;
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);   // past the last row: nothing
        return out;
    }
    let w = (e.info.x * POOL_UNIT_ROWS + row) * 3u;
    let w0 = pool[w];
    let w1 = pool[w + 1u];
    let dpos = vec4<f32>(f32(lo_i16(w0)), f32(hi_i16(w0)), f32(lo_i16(w1)), f32(hi_i16(w1)));
    return sphere_vertex(vertexIndex, dpos, unorm8x4_of(pool[w + 2u]),
                         e.anchor, e.range, e.rot0.xyz, e.rot1.xyz, e.rot2.xyz);
}

fn sphere_vertex(
    vertexIndex : u32,
    dpos : vec4<f32>,
    colour : vec4<f32>,
    anchor : vec4<f32>,
    range : vec4<f32>,
    r0 : vec3<f32>, r1 : vec3<f32>, r2 : vec3<f32>,
) -> VertexOut {
    // The quad's corner from the vertex index, by arithmetic. A `var` array of
    // six vec2 is scratch memory the shader initialises on *every* vertex --
    // six stores to fetch eight bytes -- and at a million spheres a frame that
    // is not a detail.
    //
    // The two triangles are (LL, LR, UR) and (LL, UR, UL), which is the pair
    // that *tiles* the square. An index mapping that looks tidier -- 0,1,2 then
    // 1,2,3 -- leaves a wedge of it uncovered, and every sphere then renders
    // with a bite out of one side: 13% of its area, which reads as erosion
    // along one diagonal and cost a morning to find.
    let corner = vec2<f32>(
        select(-1.0, 1.0, vertexIndex == 1u || vertexIndex == 2u || vertexIndex == 4u),
        select(-1.0, 1.0, vertexIndex >= 2u && vertexIndex != 3u),
    );

    // The chunk anchor is float64 on the CPU side, subtracted against the
    // camera-relative target in double before it lands in this float32
    // uniform (PRD-103 Phase A): position precision never depends on where
    // in the world the structure sits.
    let centre = anchor.xyz + placed_by(r0, r1, r2, dpos.xyz * anchor.w);
    let centreView = (u.view * vec4<f32>(centre, 1.0)).xyz;

    // The radius rides in `dpos.w` -- the lane occlusion used to have. There is
    // no `sint16x3`, so xyz alone would have been padded back to eight bytes
    // anyway; this way the row is twelve bytes with nothing spare in it.
    let radius = range.x + dpos.w * (1.0 / 32767.0) * range.y;
    let radiusView = radius;

    var out : VertexOut;
    // A sphere whose centre is at or behind the eye, or that contains the eye,
    // has no impostor: the widening below divides by the eye-space depth, and
    // clamping that for something *behind* the camera is what produced quads
    // of four million angstroms. `z > w` is outside clip in this engine's
    // reversed-Z, so nothing rasterises.
    let depth = -centreView.z;
    let dist2 = dot(centreView, centreView);
    if (depth <= 0.0 || dist2 <= radiusView * radiusView) {
        out.clip       = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.colour     = vec4<f32>(0.0);
        out.centreView = centreView;
        out.radiusView = radiusView;
        out.cornerView = centreView;
        out.occlusion  = 0.0;
        out.fade       = range.zw;
        return out;
    }
    // **The quad that bounds the sphere.** Two factors: `axis` = |c| / -c.z,
    // because the quad lies at depth -c.z while the silhouette is measured
    // along the line of sight; and `widen` = 1/sqrt(1 - (r/|c|)^2), the
    // silhouette's own growth, 1 for a distant sphere and diverging as the eye
    // reaches it.
    //
    // It used to be `axis * axis`. On axis that is the same number and it went
    // unnoticed; off axis it is `axis` too many, and `axis` reaches **seven
    // hundred** for a sphere nearly perpendicular to the view. The quad then
    // reached 4,029,938 A, and at that size the ray test's discriminant loses
    // precision and returns NaN -- which `disc < 0.0` does not catch, so the
    // fragment is shaded at a NaN hit. Those were the coloured streaks.
    // `AXIS_MAX` bounds it: the largest a *visible* sphere reaches over 54
    // cameras is 1.814.
    let axis = min(length(centreView) / depth, AXIS_MAX);
    let widen = inverseSqrt(max(1.0 - radiusView * radiusView / dist2, 1e-4));
    let reach = radiusView * QUAD_GROWTH * axis * widen;
    // **At the sphere's near point.** A quad through the centre is behind half
    // the sphere, so one whose centre is past the near plane is clipped away
    // whole while its cap is still in view -- popping along the near plane as
    // the camera turns. Measured both ways at the same six cameras: removing
    // this made the interior markedly worse, so it stays.
    out.cornerView = centreView + vec3<f32>(corner * reach, radiusView);
    out.clip       = u.proj * vec4<f32>(out.cornerView, 1.0);
    out.colour     = colour;
    out.fade       = range.zw;
    out.centreView = centreView;
    out.radiusView = radiusView;
    // **Derived, not stored.** This was a per-atom sint16 that `_pack_rows`
    // filled with 1.0 and no path ever varied -- zero entropy in every
    // container measured, for 16 bits an atom. Baked ambient occlusion is
    // worth having, but as an optional sidecar rather than a field the whole
    // file pays for.
    out.occlusion  = 1.0;
    return out;
}

//: The same sphere, without a per-pixel depth.
//:
//: `frag_depth` is what makes an impostor a real primitive: the sphere
//: interpenetrates its neighbours instead of being a card at one depth. It also
//: **turns off early depth rejection**, so in a structure hundreds of layers
//: deep every hidden sphere is still shaded -- measured at a third of the frame
//: on a dense view.
//:
//: A sphere a few pixels across has no interpenetration to show, so far chunks
//: take this entry point and near ones take `fs_main`. The renderer picks per
//: chunk, from the same projected bead size the level ladder is built on.
//: The same sphere again, mid-handover -- **kept or discarded whole**, never
//: made translucent.
//:
//: `u.chunkRange.z` is the fraction of pixels this chunk claims and
//: `u.chunkRange.w` is where its slice of the hash range starts; a parent and
//: the children replacing it partition [0, 1) between them, so every pixel is
//: claimed exactly once.
//:
//: This used to scale **alpha** and blend. That is right for one translucent
//: surface and wrong for a hundred thousand opaque spheres: every layer of the
//: cloud blends again, so the model washes out into coloured mush, and because
//: the result depends on the order the chunks were submitted in, it smears and
//: shimmers the moment the camera rotates. Stochastic coverage keeps every
//: sphere opaque, lets the depth test do the compositing, and does not care
//: about order at all.
@fragment
fn fs_fade(in: VertexOut) -> @location(0) vec4<f32> {
    if (!dither_keep_at(in.clip.xy, in.fade)) {
        discard;
    }
    return sphere_colour(in);
}

//: The sphere, shaded, with no depth written. A plain function rather than an
//: entry point because WGSL will not let one entry point call another, and two
//: of them want exactly this.
fn sphere_colour(in: VertexOut) -> vec4<f32> {
    // The prelude's sphere (PRD-128 WP9/WP4 second pass): the same precise
    // intersection the plain impostors use -- closest-approach discriminant,
    // orthographic rays when the projection is -- and the same section
    // planes, now **capped**: a cut through a container's atoms reads solid,
    // where this used to discard the cut atom's front and show its hollow.
    let h = sphere_surface(in.cornerView, in.centreView, in.radiusView);
    if (!h.ok) {
        discard;
    }
    var s : Surface;
    s.colour    = in.colour;
    s.normal    = h.normal;
    s.viewPos   = h.hit;
    s.occlusion = in.occlusion;
    return shade(s, true);
}

@fragment
fn fs_flat(in: VertexOut) -> @location(0) vec4<f32> {
    return sphere_colour(in);
}

@fragment
fn fs_main(in: VertexOut) -> FragOut {
    let h = sphere_surface(in.cornerView, in.centreView, in.radiusView);
    if (!h.ok) {
        discard;
    }
    var s : Surface;
    s.colour    = in.colour;
    s.normal    = h.normal;
    s.viewPos   = h.hit;
    s.occlusion = in.occlusion;

    let clip = u.proj * vec4<f32>(h.hit, 1.0);

    var out : FragOut;
    out.colour = shade(s, true);
    out.depth  = clip.z / clip.w;
    return out;
}
