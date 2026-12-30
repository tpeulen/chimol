// Capped-cylinder impostors: one analytic cylinder per bond, as two triangles.
//
// Why not a tessellated cylinder
// ------------------------------
// `_build_stick_mesh` sweeps a twelve-sided tube along every bond: 33,216
// vertices and 11,072 triangles for T4 lysozyme's sticks, rebuilt in NumPy every
// time anything about the scene changes. An impostor is **two** triangles per
// bond, and it is not the cheaper approximation of the two -- it is the exact
// cylinder, where a twelve-sided tube is a prism whose silhouette is visibly
// faceted at close range.
//
// This is the same argument `impostor.wgsl` makes for spheres, and the two
// shaders are deliberately similar: a screen-facing quad sized to contain the
// primitive, an analytic intersection in the fragment stage, and `frag_depth`
// written from the hit so the primitive interpenetrates its neighbours instead
// of sorting against them as a flat card.
//
// The one thing a stick needs that a sphere does not is **two colours**. PyMOL
// splits a bond at its midpoint so each half carries its atom's colour, and a
// single-colour cylinder makes a heteroatom bond read as belonging to whichever
// end won. The split is a plane test on the hit point, which costs one dot
// product.

struct InstanceIn {
    // xyz start, w radius (model units)
    @location(0) startRadius : vec4<f32>,
    // xyz end, w the end style bits (`CAP_*`, PRD-128 WP18) as a small float
    @location(1) endStyle    : vec4<f32>,
    @location(2) colourStart : vec4<f32>,
    @location(3) colourEnd   : vec4<f32>,
    // The baked occlusion at the start and at the end (unorm16x2).
    @location(4) occlusion   : vec2<f32>,
};

// ---- PRD-128 WP18: how a stick ends ------------------------------------------
//
// A stick half-bond used to end in a flat disc at both ends, and nothing was
// drawn at the atom: every elbow showed the cut ellipse of its neighbour as a
// notch, and every free end (a carbonyl O, a terminal N) was a sawn-off pipe.
// ChimeraX's stick style draws the atom as a sphere of the bond's radius; here
// the half-cylinder itself ends in that hemisphere -- a capsule -- so the joint
// is round with no second primitive. The hemisphere at the midpoint end would
// lie inside the coaxial neighbour of the same radius and never be seen, so the
// sticks builder asks for a round *start* (the atom) only.
//
// Bit 2 says the instance is one atom's half: its two colours (and occlusions)
// are the same atom's at the atom and at the midpoint, and the shader blends
// between them along the axis instead of splitting at the middle.
const CAP_ROUND_START : u32 = 1u;
const CAP_ROUND_END   : u32 = 2u;
const CAP_GRADIENT    : u32 = 4u;

struct VertexOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) colourStart : vec4<f32>,
    @location(1) colourEnd   : vec4<f32>,
    // The cylinder in *view* space: the fragment stage intersects there, so it
    // needs no matrices and no inverse.
    @location(2) baseView    : vec3<f32>,
    @location(3) axisView    : vec3<f32>,
    @location(4) cornerView  : vec3<f32>,
    // Radius, occlusion at the start, occlusion at the end.
    @location(5) radiusOcc   : vec3<f32>,
    // PRD-128 WP2: this bond's visibility-buffer id (object | row), read only
    // by `fs_vis`.
    @location(6) @interpolate(flat) visId : u32,
    // PRD-128 WP18: the end style bits (`CAP_*`).
    @location(7) @interpolate(flat) caps : u32,
};

//: How much wider than the radius the quad is drawn. As with the sphere: the
//: silhouette of a cylinder in perspective is slightly larger than its radius,
//: and a tight quad clips the rim of every near bond.
const QUAD_GROWTH : f32 = 1.4;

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
    return cylinder_vertex(vertexIndex, instanceIndex, inst);
}

fn cylinder_vertex(vertexIndex : u32, instanceIndex : u32, inst : InstanceIn) -> VertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vertexIndex];

    let a = (u.view * vec4<f32>(inst.startRadius.xyz, 1.0)).xyz;
    let b = (u.view * vec4<f32>(inst.endStyle.xyz, 1.0)).xyz;
    let radius = inst.startRadius.w;

    var out : VertexOut;
    out.cornerView = cylinder_quad_corner(a, b, radius, corner);
    out.clip        = u.proj * vec4<f32>(out.cornerView, 1.0);
    out.colourStart = inst.colourStart;
    out.colourEnd   = inst.colourEnd;
    out.baseView    = a;
    out.axisView    = b - a;
    out.radiusOcc   = vec3<f32>(radius, clamp(inst.occlusion, vec2<f32>(0.0), vec2<f32>(1.0)));
    out.visId       = bitcast<u32>(u.clipInfo.z) | instanceIndex;
    out.caps        = cap_bits(inst.endStyle.w);
    return out;
}

//: Screen-space position (isotropic: NDC over the projection's diagonal) of a
//: view-space point.
fn cyl_screen(p : vec3<f32>) -> vec2<f32> {
    let c = u.proj * vec4<f32>(p, 1.0);
    return vec2<f32>(c.x / (c.w * u.proj[0][0]), c.y / (c.w * u.proj[1][1]));
}

//: The view-space point on the eye ray through screen point ``s`` at depth ``z``.
fn cyl_unscreen(s : vec2<f32>, z : f32) -> vec3<f32> {
    let P = u.proj;
    let ndc = s * vec2<f32>(P[0][0], P[1][1]);
    let w = P[2][3] * z + P[3][3];
    return vec3<f32>((ndc.x * w - P[2][0] * z - P[3][0]) / P[0][0],
                     (ndc.y * w - P[2][1] * z - P[3][1]) / P[1][1], z);
}

//: PRD-128 WP3: the bond's quad as the **oriented** rectangle that bounds its
//: projection, not a view-space box around the segment.
//:
//: A capped cylinder lies inside the capsule of its two end spheres, so its
//: projection lies inside the hull of their projections; each of those has an
//: exact screen rectangle (`sphere_quad_corner`, Mara & McGuire). The quad is
//: the rectangle aligned with the projected axis that holds both -- exact
//: along the axis and across it, wasting only the corners beyond the round
//: caps. The box it replaces was the segment's view-space extent plus 1.4
//: radii on both axes: for a bond lying diagonally on screen most of it was
//: empty, and in perspective it was not even conservative for the nearer end.
//: A hexagon was considered (the PRD's word): its cap points either push the
//: sides outward or take eight vertices, and the sides are most of a bond.
//:
//: A bond reaching the eye plane keeps the old box.
fn cylinder_quad_corner(a : vec3<f32>, b : vec3<f32>, radius : f32,
                        corner : vec2<f32>) -> vec3<f32> {
    let mid = 0.5 * (a + b);
    let ortho = u.proj[2][3] == 0.0;
    let near_a = -a.z - radius;
    let near_b = -b.z - radius;
    if (!ortho && (near_a <= 1e-3 * radius || near_b <= 1e-3 * radius)) {
        let half = 0.5 * abs(b - a) + vec3<f32>(radius) * QUAD_GROWTH;
        return mid + vec3<f32>(corner * half.xy, 0.0);
    }
    // The two end spheres' screen rectangles: centre and half extent.
    let a0 = cyl_screen(sphere_quad_corner(a, radius, vec2<f32>(-1.0, -1.0)));
    let a1 = cyl_screen(sphere_quad_corner(a, radius, vec2<f32>(1.0, 1.0)));
    let b0 = cyl_screen(sphere_quad_corner(b, radius, vec2<f32>(-1.0, -1.0)));
    let b1 = cyl_screen(sphere_quad_corner(b, radius, vec2<f32>(1.0, 1.0)));
    let ca = 0.5 * (a0 + a1);
    let ha = 0.5 * abs(a1 - a0);
    let cb = 0.5 * (b0 + b1);
    let hb = 0.5 * abs(b1 - b0);
    var d = cb - ca;
    let len = length(d);
    if (len > 1e-9) {
        d = d / len;
    } else {
        d = vec2<f32>(1.0, 0.0);
    }
    let n = vec2<f32>(-d.y, d.x);
    // Support of each rectangle along d and n.
    let sda = ha.x * abs(d.x) + ha.y * abs(d.y);
    let sna = ha.x * abs(n.x) + ha.y * abs(n.y);
    let sdb = hb.x * abs(d.x) + hb.y * abs(d.y);
    let snb = hb.x * abs(n.x) + hb.y * abs(n.y);
    let lo_d = min(dot(ca, d) - sda, dot(cb, d) - sdb);
    let hi_d = max(dot(ca, d) + sda, dot(cb, d) + sdb);
    let lo_n = min(dot(ca, n) - sna, dot(cb, n) - snb);
    let hi_n = max(dot(ca, n) + sna, dot(cb, n) + snb);
    // A hair beyond, as for the sphere: a pixel centre on the silhouette is
    // never left out by rounding.
    let grow_d = 0.0025 * (hi_d - lo_d);
    let grow_n = 0.0025 * (hi_n - lo_n) + 1e-7;
    let td = select(lo_d - grow_d, hi_d + grow_d, corner.x > 0.0);
    let tn = select(lo_n - grow_n, hi_n + grow_n, corner.y > 0.0);
    // Laid on the plane through the bond's middle: any depth on the pixel's
    // ray serves, the fragment stage takes only its direction.
    return cyl_unscreen(d * td + n * tn, mid.z);
}

//: The end style bits carried in the end row's ``w`` (a small whole float).
fn cap_bits(w : f32) -> u32 {
    return u32(clamp(round(w), 0.0, 255.0));
}

//: Where a ray is inside a convex piece: ``[t0, t1]`` with the outward normal
//: at each end of the interval.
struct Span {
    t0 : f32,
    t1 : f32,
    n0 : vec3<f32>,
    n1 : vec3<f32>,
    ok : bool,
};

//: A sphere's span, from the ray's closest approach (no ``b*b - c``
//: cancellation for a distant stick: the fault WP2 found in the sphere).
fn sphere_span(origin : vec3<f32>, dir : vec3<f32>, centre : vec3<f32>, radius : f32) -> Span {
    var s : Span;
    s.ok = false;
    let tc = dot(centre - origin, dir);
    let off = origin + dir * tc - centre;
    let r2 = radius * radius;
    let d2 = dot(off, off);
    if (d2 > r2) {
        return s;
    }
    let h = sqrt(r2 - d2);
    s.t0 = tc - h;
    s.t1 = tc + h;
    s.n0 = (off - dir * h) / radius;
    s.n1 = (off + dir * h) / radius;
    s.ok = true;
    return s;
}

//: The ray's span inside the stick's body: the tube between the two end
//: planes. ``tube_front`` says the span starts on the tube's side (not on an
//: end plane): a hemisphere at either end lies inside the infinite tube, so it
//: can then never be in front, and the round ends need no test at all.
struct BodySpan {
    span       : Span,
    tube_front : bool,
};

fn body_span(origin : vec3<f32>, dir : vec3<f32>, baseView : vec3<f32>, axisView : vec3<f32>,
             radius : f32) -> BodySpan {
    var res : BodySpan;
    res.span.ok = false;
    res.tube_front = false;
    let axisLength = length(axisView);
    if (axisLength <= 1e-6 * radius) {
        return res;
    }
    let axis = axisView / axisLength;
    let oc = origin - baseView;
    let dPerp = dir - axis * dot(dir, axis);
    let ocPerp = oc - axis * dot(oc, axis);
    let qa = dot(dPerp, dPerp);
    let r2 = radius * radius;

    // The infinite tube. Solved from the closest approach in the plane
    // across the axis, like the spheres, so a distant stick's rim is not
    // rounding noise.
    var tt0 = -1e30;
    var tt1 = 1e30;
    var tn0 = vec3<f32>(0.0, 0.0, 1.0);
    var tn1 = vec3<f32>(0.0, 0.0, 1.0);
    if (qa > 1e-12) {
        let tc = -dot(dPerp, ocPerp) / qa;
        let m = ocPerp + dPerp * tc;
        let m2 = dot(m, m);
        if (m2 > r2) {
            return res;
        }
        let h = sqrt((r2 - m2) / qa);
        tt0 = tc - h;
        tt1 = tc + h;
        tn0 = (ocPerp + dPerp * tt0) / radius;
        tn1 = (ocPerp + dPerp * tt1) / radius;
    } else if (dot(ocPerp, ocPerp) > r2) {
        // Along the axis: inside the tube everywhere or nowhere.
        return res;
    }

    // The slab between the two end planes.
    let a0 = dot(oc, axis);
    let a1 = dot(dir, axis);
    var s0 = -1e30;
    var s1 = 1e30;
    var sn0 = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(a1) > 1e-12) {
        let ta = (0.0 - a0) / a1;
        let tb = (axisLength - a0) / a1;
        s0 = min(ta, tb);
        s1 = max(ta, tb);
        // Entering through the base plane when travelling along the axis.
        sn0 = select(axis, -axis, a1 > 0.0);
    } else if (a0 < 0.0 || a0 > axisLength) {
        return res;
    }

    res.span.t0 = tt0;
    res.span.n0 = tn0;
    res.tube_front = true;
    if (s0 > tt0) {
        res.span.t0 = s0;
        res.span.n0 = sn0;
        res.tube_front = false;
    }
    res.span.t1 = tt1;
    res.span.n1 = tn1;
    if (s1 < tt1) {
        res.span.t1 = s1;
        res.span.n1 = -sn0;
    }
    res.span.ok = res.span.t0 <= res.span.t1;
    return res;
}

//: The smallest span that holds both: their union where they overlap, as the convex pieces of
//: one stick do.
fn wider_span(a : Span, b : Span) -> Span {
    if (!b.ok) {
        return a;
    }
    if (!a.ok) {
        return b;
    }
    var res = a;
    if (b.t0 < a.t0) {
        res.t0 = b.t0;
        res.n0 = b.n0;
    }
    if (b.t1 > a.t1) {
        res.t1 = b.t1;
        res.n1 = b.n1;
    }
    return res;
}

//: The ray's span inside the whole stick: the body, with a hemisphere -- a
//: whole sphere, the tube covers the rest -- at each end whose `CAP_ROUND_*`
//: bit is set. Every piece is convex and the union is convex,
//: so the span is the smallest start and the largest end of the pieces the
//: ray meets. A zero-length stick with a round end is a sphere: an atom shown
//: as sticks with no bond to draw.
//:
//: The two ends are written out, not looped over: the software adapter of Windows (seen on
//: Server 2022, build 20348) loses the device over that loop, and the program its windows.
fn stick_union(body : Span, origin : vec3<f32>, dir : vec3<f32>, baseView : vec3<f32>,
               axisView : vec3<f32>, radius : f32, caps : u32) -> Span {
    var res = body;
    if ((caps & CAP_ROUND_START) != 0u) {
        res = wider_span(res, sphere_span(origin, dir, baseView, radius));
    }
    if ((caps & CAP_ROUND_END) != 0u) {
        res = wider_span(res, sphere_span(origin, dir, baseView + axisView, radius));
    }
    return res;
}

fn stick_span(origin : vec3<f32>, dir : vec3<f32>, baseView : vec3<f32>, axisView : vec3<f32>,
              radius : f32, caps : u32) -> Span {
    let body = body_span(origin, dir, baseView, axisView, radius);
    return stick_union(body.span, origin, dir, baseView, axisView, radius, caps);
}

//: Where the ray through ``cornerView`` first meets the stick from
//: ``baseView`` along ``axisView`` (view space). Shared by the forward shader,
//: the visibility pass and its resolve, the halo mask and OIT,
//: so none of them can drift.
struct CylinderHit {
    hit      : vec3<f32>,
    normal   : vec3<f32>,
    // Where along the axis, 0 at the base and 1 at the end.
    fraction : f32,
    ok       : bool,
};

fn cylinder_hit(cornerView : vec3<f32>, baseView : vec3<f32>, axisView : vec3<f32>,
                radius : f32, caps : u32) -> CylinderHit {
    var res : CylinderHit;
    res.ok = false;
    // The eye ray through the quad point. Orthographic rays are parallel to
    // -z through it.
    let ray = eye_ray(cornerView);
    let body = body_span(ray.origin, ray.dir, baseView, axisView, radius);
    var sp = body.span;
    // The common case decided by the body alone: the ray enters through the
    // tube's side, in front of the eye, so no round end can be nearer. Only
    // the rest -- the end faces, the pixels past the body, a camera inside
    // -- pay for the spheres.
    if (!(body.span.ok && body.tube_front && body.span.t0 > 0.0) && (caps & 3u) != 0u) {
        sp = stick_union(body.span, ray.origin, ray.dir, baseView, axisView, radius, caps);
    }
    if (!sp.ok) {
        return res;
    }
    // The near side first; a camera inside a stick sees its far side.
    var t = sp.t0;
    var normal = sp.n0;
    if (t <= 0.0) {
        t = sp.t1;
        normal = sp.n1;
    }
    if (t <= 0.0) {
        return res;
    }
    res.hit = ray.origin + ray.dir * t;
    res.normal = normalize(normal);
    let axisLength = length(axisView);
    res.fraction = 0.0;
    if (axisLength > 1e-12) {
        res.fraction = clamp(dot(res.hit - baseView, axisView) / (axisLength * axisLength), 0.0, 1.0);
    }
    res.ok = true;
    return res;
}

//: The stick's visible surface under the section planes: its
//: own hit where kept; where cut and capped, the plane's ellipse through it.
//: The stick is convex, so its inside along the ray is the one span above.
fn cylinder_surface(cornerView : vec3<f32>, baseView : vec3<f32>, axisView : vec3<f32>,
                    radius : f32, caps : u32) -> CylinderHit {
    var h = cylinder_hit(cornerView, baseView, axisView, radius, caps);
    if (!h.ok || !clipped(h.hit)) {
        return h;
    }
    h.ok = false;
    if (!section_caps()) {
        return h;
    }
    let ray = eye_ray(cornerView);
    let sp = stick_span(ray.origin, ray.dir, baseView, axisView, radius, caps);
    let t_in = dot(h.hit - ray.origin, ray.dir);
    let cut = section_cut(ray.origin, ray.dir, t_in, sp.t1);
    if (!cut.ok || cut.plane < 0) {
        return h;
    }
    h.hit = ray.origin + ray.dir * cut.t;
    h.normal = -u.clipPlanes[cut.plane].xyz;
    let axisLength = length(axisView);
    if (axisLength > 1e-12) {
        h.fraction = clamp(dot(h.hit - baseView, axisView) / (axisLength * axisLength), 0.0, 1.0);
    }
    h.ok = true;
    return h;
}

//: The colour and occlusion at a hit: split at the midpoint for a two-colour
//: bond, blended along the axis for one atom's half (`CAP_GRADIENT`).
fn stick_colour(caps : u32, fraction : f32, start : vec4<f32>, end : vec4<f32>) -> vec4<f32> {
    if ((caps & CAP_GRADIENT) != 0u) {
        return mix(start, end, fraction);
    }
    return select(end, start, fraction < 0.5);
}

fn stick_occlusion(caps : u32, fraction : f32, occ : vec2<f32>) -> f32 {
    if ((caps & CAP_GRADIENT) != 0u) {
        return mix(occ.x, occ.y, fraction);
    }
    return select(occ.y, occ.x, fraction < 0.5);
}

@fragment
fn fs_main(in: VertexOut) -> FragOut {
    // With the section test (and its caps), which this shader never had:
    // a cut through sticks left every bond whole.
    let h = cylinder_surface(in.cornerView, in.baseView, in.axisView, in.radiusOcc.x, in.caps);
    if (!h.ok) {
        discard;
    }

    let hit = h.hit;
    // The colour split, at the midpoint plane: each half carries its own atom's
    // colour, as PyMOL's sticks do (or, for one atom's half, its colour and
    // baked occlusion blended towards the midpoint's: PRD-128 WP18).
    var s : Surface;
    s.colour    = stick_colour(in.caps, h.fraction, in.colourStart, in.colourEnd);
    s.normal    = h.normal;
    s.viewPos   = hit;
    s.occlusion = stick_occlusion(in.caps, h.fraction, in.radiusOcc.yz);

    let clip = u.proj * vec4<f32>(hit, 1.0);

    var out : FragOut;
    out.colour = shade(s, true);
    out.depth  = clip.z / clip.w;
    return out;
}

// ---- PRD-128 WP2: the visibility buffer --------------------------------------
//
// As for spheres (`impostor.wgsl`): the visibility pass writes the bond's id
// and the hit's normal instead of a colour, and the resolve shades each
// visible pixel once. Bit 23 of the id says which half was hit -- which end's
// colour -- so the resolve needs no second intersection to choose it.

@fragment
fn fs_vis(in: VertexOut) -> VisOut {
    let h = cylinder_surface(in.cornerView, in.baseView, in.axisView, in.radiusOcc.x, in.caps);
    if (!h.ok) {
        discard;
    }
    let clip = u.proj * vec4<f32>(h.hit, 1.0);
    var out : VisOut;
    // A gradient half has one colour family; its bit says nothing and the
    // resolve re-derives the fraction from the hit.
    out.id = vec2<u32>(in.visId | select(VIS_PHASE_BIT, 0u, h.fraction < 0.5),
                       oct_encode(h.normal));
    out.depth = clip.z / clip.w;
    return out;
}

@group(1) @binding(0) var visIds : texture_2d<u32>;   // rg32uint: id, normal
@group(1) @binding(1) var<storage, read> rowsA : array<u32>;
@group(1) @binding(2) var<storage, read> rowsB : array<u32>;
@group(1) @binding(3) var<uniform> frame : ResolveFrame;

// A cylinder row: start + radius (4 x f32), end + style (4 x f32), two colours
// (unorm8x4 each), two occlusions (unorm16x2) -- `pack_rows`' 44 bytes.
const CYL_ROW_WORDS : u32 = 11u;

@vertex
fn vs_resolve(@builtin(vertex_index) i : u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
    let texel = textureLoad(visIds, vec2<i32>(pos.xy), 0);
    let id = texel.x;
    let mine = bitcast<u32>(u.clipInfo.z) & VIS_OBJECT_MASK;
    if (id == 0u || (id & VIS_OBJECT_MASK) != mine) {
        discard;
    }
    let base = (id & VIS_INDEX_MASK) * CYL_ROW_WORDS;
    let a = vec3<f32>(bitcast<f32>(rowsA[base]), bitcast<f32>(rowsA[base + 1u]),
                      bitcast<f32>(rowsA[base + 2u]));
    let radius = bitcast<f32>(rowsA[base + 3u]);
    let b = vec3<f32>(bitcast<f32>(rowsA[base + 4u]), bitcast<f32>(rowsA[base + 5u]),
                      bitcast<f32>(rowsA[base + 6u]));
    let caps = cap_bits(bitcast<f32>(rowsA[base + 7u]));
    let far = (id & VIS_PHASE_BIT) != 0u;
    let colourA = unpack4x8unorm(rowsA[base + 8u]);
    let colourB = unpack4x8unorm(rowsA[base + 9u]);
    // unorm16x2 by hand (the packing builtins are not trusted on Metal: WP2).
    let occBits = rowsA[base + 10u];
    let occ = vec2<f32>(f32(occBits & 0xFFFFu), f32(occBits >> 16u)) / 65535.0;

    let aView = (u.view * vec4<f32>(a, 1.0)).xyz;
    let bView = (u.view * vec4<f32>(b, 1.0)).xyz;
    // The pixel's ray at the bond's mid depth -- any point of the ray serves,
    // the hit is taken along its direction -- and the carried normal, as for
    // spheres: the rim is decided by the visibility pass, not re-decided here.
    let corner = vis_ray_point(pos.xy, frame.viewport, 0.5 * (aView.z + bView.z));
    let h = cylinder_surface(corner, aView, bView - aView, radius, caps);
    var hit = corner;
    var fraction = select(0.0, 1.0, far);
    if (h.ok) {
        hit = h.hit;
        if ((caps & CAP_GRADIENT) != 0u) {
            fraction = h.fraction;
        }
    }
    var s : Surface;
    s.colour    = stick_colour(caps, fraction, colourA, colourB);
    s.normal    = oct_decode(texel.y);
    s.viewPos   = hit;
    s.occlusion = stick_occlusion(caps, fraction, occ);
    return shade(s, true);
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
    @location(5) flag : u32,
) -> VertexOut {
    var out = cylinder_vertex(vertexIndex, instanceIndex, inst);
    out.visId = flag;
    if (flag == 0u) {
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    }
    return out;
}

struct MaskOut {
    @location(0) mask : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_mask(in: VertexOut) -> MaskOut {
    let h = cylinder_surface(in.cornerView, in.baseView, in.axisView, in.radiusOcc.x, in.caps);
    if (in.visId == 0u || !h.ok) {
        discard;
    }
    let clip = u.proj * vec4<f32>(h.hit, 1.0);
    var out : MaskOut;
    out.mask = vec4<f32>(1.0);
    out.depth = clamp((clip.z / clip.w) * (1.0 + u.clipInfo.w), 0.0, 1.0);
    return out;
}

// PRD-128 WP8: the bond into the order-independent targets.
struct OitBondOut {
    @location(0) accum  : vec4<f32>,
    @location(1) reveal : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_oit(in: VertexOut) -> OitBondOut {
    let h = cylinder_surface(in.cornerView, in.baseView, in.axisView, in.radiusOcc.x, in.caps);
    if (!h.ok) {
        discard;
    }
    var s : Surface;
    s.colour    = stick_colour(in.caps, h.fraction, in.colourStart, in.colourEnd);
    s.normal    = h.normal;
    s.viewPos   = h.hit;
    s.occlusion = stick_occlusion(in.caps, h.fraction, in.radiusOcc.yz);
    let o = oit_out(shade(s, true), h.hit);
    let clip = u.proj * vec4<f32>(h.hit, 1.0);
    var out : OitBondOut;
    out.accum = o.accum;
    out.reveal = o.reveal;
    out.depth = clip.z / clip.w;
    return out;
}
