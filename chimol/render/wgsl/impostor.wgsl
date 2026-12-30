// Sphere impostors: one analytic sphere per instance, drawn as two triangles.
//
// Why not a tessellated sphere
// ----------------------------
// A mesh sphere at chimol's subdivision costs ~270 triangles; 148L's space-fill
// is 374,112 of them. An impostor is **2**, and it is not the cheaper
// approximation of the two -- a tessellation is a polyhedron and this is the
// sphere. The scene builder already emits the bead path this way
// (`kind == "points"`, world radii), because at 234,184 beads a nuclear pore is
// 234k vertices as impostors and 37 million as meshes.
//
// The quad is built in *view* space, so it faces the camera by construction and
// no billboard rotation is needed. It is grown by a factor over the radius: the
// silhouette of a sphere seen in perspective is slightly larger than its
// radius, and a tight quad clips the rim of every near sphere.
//
// One deliberate upgrade over the OpenGL point-sprite path: this writes
// `frag_depth` from the ray-sphere hit, so an impostor *interpenetrates* its
// neighbours the way a mesh sphere does. GL computes the sphere normal but
// never writes `gl_FragDepth`, so its spheres are flat billboards that pop in
// front of each other -- the curved intersection seams between overlapping
// atoms here are the visible difference.

struct InstanceIn {
    // xyz centre in world space, w radius (world units, or pixels when the host
    // sets pointScale to 0 -- see `flags.z`)
    @location(0) sphere    : vec4<f32>,
    @location(1) colour    : vec4<f32>,
    @location(2) occlusion : f32,
};

struct VertexOut {
    @builtin(position) clip  : vec4<f32>,
    @location(0) colour      : vec4<f32>,
    // Centre and radius in *view* space: the fragment stage intersects there,
    // so it needs no matrices and no inverse.
    @location(1) centreView  : vec3<f32>,
    @location(2) radiusView  : f32,
    @location(3) cornerView  : vec3<f32>,
    @location(4) occlusion   : f32,
    // PRD-128 WP2: this sphere's visibility-buffer id (object | phase |
    // instance), read only by `fs_vis`.
    @location(5) @interpolate(flat) visId : u32,
};

//: How much wider than the radius the quad is drawn. 1.0 clips the silhouette of
//: a sphere near the camera, because perspective makes its outline larger than
//: its radius; the excess is discarded by the intersection test and costs
//: nothing but a few fragments.
const QUAD_GROWTH : f32 = 1.5;

struct FragOut {
    @location(0) colour : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) instanceIndex : u32,
    inst: InstanceIn,
) -> VertexOut {
    return impostor_vertex(vertexIndex, instanceIndex, inst);
}

fn impostor_vertex(vertexIndex : u32, instanceIndex : u32, inst : InstanceIn) -> VertexOut {
    // Two triangles from six indices, with no vertex buffer: the corner is a
    // function of the index. A quad this small is cheaper to derive than to
    // upload and bind.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vertexIndex];

    let centreView = (u.view * vec4<f32>(inst.sphere.xyz, 1.0)).xyz;

    // A bead's radius is a distance in the model, so it grows as the camera
    // approaches the way a mesh sphere does. Every other glyph means a count of
    // *pixels* by `radius`, and a pixel size has to be converted back into a
    // view-space extent at this fragment's depth -- `pointScale` is pixels per
    // world unit at unit depth, so the inverse is a division by it. Doing the
    // conversion here leaves the intersection below reading one radius, whatever
    // the host meant.
    var radiusView = inst.sphere.w;
    if (u.flags.w <= 0.5) {
        radiusView = inst.sphere.w * max(-centreView.z, 1e-3) / max(u.flags.z, 1e-6);
    }

    var out : VertexOut;
    out.cornerView = sphere_quad_corner(centreView, radiusView, corner);
    out.clip       = u.proj * vec4<f32>(out.cornerView, 1.0);
    out.colour     = inst.colour;
    out.centreView = centreView;
    out.radiusView = radiusView;
    out.occlusion  = clamp(inst.occlusion, 0.0, 1.0);
    out.visId      = bitcast<u32>(u.clipInfo.z) | instanceIndex;
    return out;
}

// `impostor_hit` and `impostor_colour` live in the shading prelude (PRD-128
// WP3): the instanced impostor and this one must not drift.

@fragment
fn fs_main(in: VertexOut) -> FragOut {
    let h = sphere_surface(in.cornerView, in.centreView, in.radiusView);
    if (!h.ok) {
        discard;
    }
    // Depth from the hit, not from the quad: this is what makes an impostor
    // intersect its neighbours instead of sorting against them as a flat card.
    let clip = u.proj * vec4<f32>(h.hit, 1.0);

    var out : FragOut;
    out.colour = impostor_colour(h.hit, h.normal, in.colour, in.occlusion);
    out.depth  = clip.z / clip.w;
    return out;
}

// ---- PRD-128 WP2: the visibility buffer --------------------------------------
//
// `fs_vis` is `fs_main` without the shading: the same hit, the same section
// test, the same depth, and the sphere's id instead of a colour. Overdrawn
// fragments -- and a dense space-fill at 4K overdraws several times, with
// early depth rejection off because the depth is per pixel -- then cost a
// ray-sphere test, not `shade()`. `fs_resolve` shades each visible pixel
// once, from the id, with the same two functions.

// `VisOut`, the octahedral normal and the id layout live in the shading
// prelude (shared with the cylinder and mesh visibility passes).

@fragment
fn fs_vis(in: VertexOut) -> VisOut {
    let h = sphere_surface(in.cornerView, in.centreView, in.radiusView);
    if (!h.ok) {
        discard;
    }
    let clip = u.proj * vec4<f32>(h.hit, 1.0);
    var out : VisOut;
    out.id = vec2<u32>(in.visId, oct_encode(h.normal));
    out.depth = clip.z / clip.w;
    return out;
}

@group(1) @binding(0) var visIds : texture_2d<u32>;   // rg32uint: id, normal
@group(1) @binding(1) var<storage, read> rowsA : array<u32>;
@group(1) @binding(2) var<storage, read> rowsB : array<u32>;
@group(1) @binding(3) var<uniform> frame : ResolveFrame;

// An impostor row: sphere (4 x f32), colour (unorm8x4), occlusion (f32).
const ROW_WORDS : u32 = 6u;

@vertex
fn vs_resolve(@builtin(vertex_index) i : u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn row_word(phase : bool, index : u32) -> u32 {
    if (phase) {
        return rowsB[index];
    }
    return rowsA[index];
}

@fragment
fn fs_resolve(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
    let texel = textureLoad(visIds, vec2<i32>(pos.xy), 0);
    let id = texel.x;
    let mine = bitcast<u32>(u.clipInfo.z) & VIS_OBJECT_MASK;
    if (id == 0u || (id & VIS_OBJECT_MASK) != mine) {
        discard;
    }
    let phase = (id & VIS_PHASE_BIT) != 0u;
    let base = (id & VIS_INDEX_MASK) * ROW_WORDS;
    let sphere = vec4<f32>(bitcast<f32>(row_word(phase, base)),
                           bitcast<f32>(row_word(phase, base + 1u)),
                           bitcast<f32>(row_word(phase, base + 2u)),
                           bitcast<f32>(row_word(phase, base + 3u)));
    let colour = unpack4x8unorm(row_word(phase, base + 4u));
    let occlusion = clamp(bitcast<f32>(row_word(phase, base + 5u)), 0.0, 1.0);

    let centreView = (u.view * vec4<f32>(sphere.xyz, 1.0)).xyz;
    var radiusView = sphere.w;
    if (u.flags.w <= 0.5) {
        radiusView = sphere.w * max(-centreView.z, 1e-3) / max(u.flags.z, 1e-6);
    }
    // The point of the sphere's quad under this pixel -- what the forward
    // path's interpolated `cornerView` is at this pixel centre: the pixel's
    // ray at the depth of the sphere's centre. Solved from the projection's
    // own rows rather than by unprojecting through its inverse: on the
    // 186k-bead virion (beads of a few pixels, a scene 7000 units deep) the
    // inverse lost the bits a bead's rim is decided by, and 4% of the pixels
    // came back shaded from the wrong point. With no skew in the projection,
    // `ndc.x * w = P00 x + P20 z + P30` and `w = P23 z + P33`; jitter rides
    // in P20/P21, an orthographic camera in P33, and both are exact here.
    let vp = frame.viewport;
    let ndc = vec2<f32>((pos.x - vp.x) / vp.z * 2.0 - 1.0,
                        1.0 - (pos.y - vp.y) / vp.w * 2.0);
    let z = centreView.z;
    let P = u.proj;
    let w = P[2][3] * z + P[3][3];
    let corner = vec3<f32>((ndc.x * w - P[2][0] * z - P[3][0]) / P[0][0],
                           (ndc.y * w - P[2][1] * z - P[3][1]) / P[1][1],
                           z);
    let normal = oct_decode(texel.y);
    // The surface point for the view direction and the depth cue: on the
    // pixel's ray, where the carried normal says the surface is (on a cap,
    // the plane's point -- `sphere_surface` decides both the same way).
    let h = sphere_surface(corner, centreView, radiusView);
    var hit = centreView + normal * radiusView;
    if (h.ok) {
        hit = h.hit;
    }
    return impostor_colour(hit, normal, colour, occlusion);
}

// ---- PRD-128 WP2: the selection halo's mask ----------------------------------
//
// The selected rows drawn again, depth-tested against the frame they are part
// of: a fragment survives where the selected primitive *is* the visible
// surface, and writes 1 into the halo's mask (`render/halo.py`). `flag` is a
// second vertex buffer, one u32 per row, 1 for a selected row. The depth is
// nudged towards the eye by `u.clipInfo.w` so the comparison with the depth
// the same primitive wrote a moment ago is never lost to rounding (a relative
// factor: reversed-Z depth spans decades across a scene).

@vertex
fn vs_mask(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) instanceIndex : u32,
    inst: InstanceIn,
    @location(3) flag : u32,
) -> VertexOut {
    var out = impostor_vertex(vertexIndex, instanceIndex, inst);
    out.visId = flag;
    if (flag == 0u) {
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);   // not selected: no fragments
    }
    return out;
}

struct MaskOut {
    @location(0) mask : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_mask(in: VertexOut) -> MaskOut {
    let h = sphere_surface(in.cornerView, in.centreView, in.radiusView);
    if (in.visId == 0u || !h.ok) {
        discard;
    }
    let clip = u.proj * vec4<f32>(h.hit, 1.0);
    var out : MaskOut;
    out.mask = vec4<f32>(1.0);
    out.depth = clamp((clip.z / clip.w) * (1.0 + u.clipInfo.w), 0.0, 1.0);
    return out;
}

// PRD-128 WP8: the sphere into the order-independent targets. It keeps its
// per-pixel depth for the test against the opaque frame (nothing is written).
struct OitSphereOut {
    @location(0) accum  : vec4<f32>,
    @location(1) reveal : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_oit(in: VertexOut) -> OitSphereOut {
    let h = sphere_surface(in.cornerView, in.centreView, in.radiusView);
    if (!h.ok) {
        discard;
    }
    let colour = impostor_colour(h.hit, h.normal, in.colour, in.occlusion);
    let o = oit_out(colour, h.hit);
    let clip = u.proj * vec4<f32>(h.hit, 1.0);
    var out : OitSphereOut;
    out.accum = o.accum;
    out.reveal = o.reveal;
    out.depth = clip.z / clip.w;
    return out;
}
