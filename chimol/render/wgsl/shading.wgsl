// The shading model, and the uniform block every pipeline shares.
//
// Prepended to each entry-point shader by `load_wgsl`, because WGSL has no
// `#include` and the alternative -- a copy of `shade()` in the mesh shader and
// another in the impostor shader -- is the exact failure this port keeps
// finding: a constant transcribed between two readers drifts, and the drift is
// invisible until someone renders the same scene both ways. A mesh sphere and
// an impostor sphere must be indistinguishable where they overlap, which is
// only true if one function shades both.
//
// Transcribed from the OpenGL backend's GLSL 120 fragment shader. Where the GL
// original documents why a term is shaped the way it is -- PyMOL's fog being a
// linear visibility between two planes, the ambient and diffuse forming a
// convex mix, occlusion damping only the terms that do not come from the
// surface colour -- those reasons carry over unchanged.
//
// One deliberate difference from GL: `occlusion` is already multiplied into
// `colour` by the scene builder, and is *also* passed separately so the terms
// that do not come from the surface (ambient, rim, environment) can be damped
// by it without counting it twice. The floor of 0.35 is the GL original's:
// damping linearly sent a deeply occluded fragment to black and swallowed whole
// helices.

struct Uniforms {
    mvp          : mat4x4<f32>,
    view         : mat4x4<f32>,
    proj         : mat4x4<f32>,
    normalMatrix : mat4x4<f32>,
    lightDir     : vec4<f32>,   // xyz used
    fillLightDir : vec4<f32>,
    fogColor     : vec4<f32>,   // rgb used, w = fogEnd
    // x key, y fill, z ambient, w specular
    intensities  : vec4<f32>,
    // x shininess, y rimStrength, z rimPower, w fogScale
    surface      : vec4<f32>,
    // x twoSided (0/1), y opacity, z pointScale (pixels per world unit at unit
    // depth), w worldRadius (0/1 -- whether an impostor's radius is a distance
    // in the model or a count of pixels)
    flags        : vec4<f32>,
    // The screen-space Gaussian surface: x decay steepness (alpha), y the iso
    // level the resolve cuts at, z the field's own opacity, w unused. Part of
    // the shared block rather than a second one because every pipeline binds
    // this block already -- a second uniform for two shaders is a second bind
    // group layout for all of them.
    gauss        : vec4<f32>,
    // Mesh position/normal compression (Esoterica `MeshData.esh` anchor+scale):
    // a mesh vertex stores its position as sint16 deltas relative to an anchor
    // at a common scale; xyz = the local anchor, w = world units per int16
    // step (0 = no compression / decode absent). The decode in the mesh vertex
    // shaders is `anchor + vec3(delta) * scale`; normals quantise to sint16
    // against 32767 and normalise on decode.
    meshAnchor   : vec4<f32>,
    // The `.chm.pto` chunk row's own range, fed per chunk from the `chm.index`
    // object: x = r_min, y = r_max - r_min. The row's radius arrives as
    // `unorm16`, already normalised to 0..1 by the hardware, so the decode is
    // `x + t * y` and the /65535 lives in the vertex format, not here.
    // zw are spare (a chunk row carries no normal).
    chunkRange   : vec4<f32>,
    // x = how many section planes are live (0..CLIP_MAX); yzw spare.
    clipInfo     : vec4<f32>,
    // **The section planes**, in *view* space: xyz the unit normal, w the
    // offset, so a fragment survives plane i when
    // `dot(viewPos, xyz) + w >= 0`. Several of them intersect, which is what
    // lets a model be opened from two sides at once -- one plane can only ever
    // make a half-space.
    //
    // View space rather than world because the impostor shaders already have
    // the fragment there: an impostor never computes a world position, and
    // making eleven million of them do so to test a plane would cost the
    // feature its keep.
    clipPlanes   : array<vec4<f32>, 6>,
    // The chunk placement's rotation, row-major, one row per vec4 (w unused).
    // A chunk decodes as `meshAnchor.xyz + rot * (dpos * meshAnchor.w)`; the
    // rotation is what lets many index rows share one payload, so an instanced
    // structure costs an index row per placement instead of its atoms.
    // Identity when the chunk is not a placement of anything.
    chunkRot     : array<vec4<f32>, 3>,
    // PRD-128 WP7: the lights' colours (rgb; white is the old picture) and
    // the material's reflectivities relative to ChimeraX's 0.8 (x diffuse,
    // y ambient; 1 is the old picture).
    keyColour    : vec4<f32>,
    fillColour   : vec4<f32>,
    ambientColour : vec4<f32>,
    material     : vec4<f32>,
};

//: Apply the chunk placement to a decoded, scaled delta.
//: Stochastic coverage for a level handover, shared by both chunk shaders.
//:
//: `u.chunkRange.z` is the fraction of pixels this chunk claims and
//: `u.chunkRange.w` is where its slice of the hash range starts. A parent and
//: the children replacing it partition [0, 1) between them, so every pixel is
//: claimed exactly once -- no pixel drawn twice, none left to the background.
//:
//: The hash is interleaved gradient noise (Jimenez): one dot product and two
//: fracts, distributing like blue noise rather than like a grid, so a
//: half-drawn surface reads as fine grain instead of as a pattern.
//:
//: Why coverage and not opacity: weighting alpha and blending is right for one
//: translucent surface and wrong for a field of them. Every layer blends
//: again, so the model washes out into haze, and the result depends on the
//: order the chunks were submitted in -- which is why it smeared and shimmered
//: under rotation.
fn dither_hash(pixel : vec2<f32>) -> f32 {
    let m = dot(pixel, vec2<f32>(0.06711056, 0.00583715));
    return fract(52.9829189 * fract(m));
}

fn dither_keep(pixel : vec2<f32>) -> bool {
    return dither_keep_at(pixel, u.chunkRange.zw);
}

//: `dither_keep` with the chunk's (share, start) given rather than read from
//: the uniform block: the pooled container draw draws many
//: chunks in one call, so each sphere carries its chunk's pair as a varying.
fn dither_keep_at(pixel : vec2<f32>, fade : vec2<f32>) -> bool {
    let share = fade.x;
    if (share >= 0.999) {
        return true;                 // not fading: every pixel is this chunk's
    }
    let h = dither_hash(pixel);
    let lo = fade.y;
    let hi = lo + share;
    // The slice can run past 1 when it straddles the end of the range; it
    // wraps rather than being clipped, which would lose those pixels to nobody.
    if (h >= lo && h < hi) {
        return true;
    }
    return hi > 1.0 && h < (hi - 1.0);
}

fn placed(delta : vec3<f32>) -> vec3<f32> {
    return placed_by(u.chunkRot[0].xyz, u.chunkRot[1].xyz, u.chunkRot[2].xyz, delta);
}

fn placed_by(r0 : vec3<f32>, r1 : vec3<f32>, r2 : vec3<f32>, delta : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(r0, delta), dot(r1, delta), dot(r2, delta));
}

//: One chunk of a pooled container draw (PRD-128 WP4, `render/chunk_pool.py`):
//: what the uniform block carries per chunk on the per-draw path, as one row
//: of a storage table the vertex stage reads by instance. 96 bytes.
struct ChunkEntry {
    anchor : vec4<f32>,   // xyz anchor (scene-anchor relative), w position scale
    range  : vec4<f32>,   // x r_min (or s_min), y r_max - r_min, z share, w dither start
    rot0   : vec4<f32>,   // placement rotation, row-major (w unused)
    rot1   : vec4<f32>,
    rot2   : vec4<f32>,
    info   : vec4<u32>,   // x first pool unit, y rows, z first global cluster, w group | flags
};

//: Rows per pool unit (`chunk_pool.UNIT_ROWS`; a chunk takes a run of
//: consecutive units) and rows per pooled cluster (`chunk_pool.CLUSTER_ROWS`).
//: A pooled instance is `block * 64 + lane`; its cluster id is
//: `entry << 10 | cluster`, so a chunk may hold up to 65536 rows.
const POOL_UNIT_ROWS : u32 = 1024u;
const POOL_CLUSTER_ROWS : u32 = 64u;

//: The low and high sint16 of a little-endian word, sign-extended. Read by
//: hand: a pooled row is raw words, not a vertex attribute.
fn lo_i16(w : u32) -> i32 {
    return bitcast<i32>(w << 16u) >> 16u;
}
fn hi_i16(w : u32) -> i32 {
    return bitcast<i32>(w) >> 16u;
}
//: unorm8x4 by hand (x = the lowest byte), the vertex format's arithmetic.
fn unorm8x4_of(w : u32) -> vec4<f32> {
    return vec4<f32>(f32(w & 255u), f32((w >> 8u) & 255u),
                     f32((w >> 16u) & 255u), f32(w >> 24u)) / 255.0;
}

//: How many section planes the block carries. Six since PRD-126 WP12:
//: two opposite planes make a slab and three a corner, and **six make a
//: box** -- an ROI's crop-view is six planes, which four could not hold.
//: The loop still stops at the live count, so unused planes cost nothing.
const CLIP_MAX : i32 = 6;

//: The sphere's impostor quad corner: the exact screen-space
//: bounding rectangle of the sphere's projection, laid on the plane through
//: its centre -- after Mara & McGuire, "2D Polyhedral Bounds of a Clipped,
//: Perspective-Projected 3D Sphere" (JCGT 2013), axis by axis: the two lines
//: from the eye tangent to the sphere's cross-section in the (a, z) plane
//: have slopes `(c_a d +- r sqrt(c_a^2 + d^2 - r^2)) / (d^2 - r^2)`, d the
//: centre's distance in front of the eye.
//:
//: The square it replaces was 1.5 radii across each way -- 2.25x the area
//: the sphere needs face-on, every extra fragment discarded after running
//: the ray test. Orthographic rays are parallel, so there the rectangle is
//: the radius itself. A sphere that reaches the eye plane has no such
//: rectangle and keeps the old square (the fragments it would draw are
//: discarded by the ray test either way).
//:
//: `corner` is (+-1, +-1); returns the view-space corner the fragment stage
//: interpolates.
fn sphere_quad_corner(centreView : vec3<f32>, radiusView : f32, corner : vec2<f32>) -> vec3<f32> {
    let d = -centreView.z;
    let r = radiusView;
    if (u.proj[2][3] == 0.0) {
        // Orthographic: w does not depend on z.
        return centreView + vec3<f32>(corner * r * 1.001, 0.0);
    }
    let den = d * d - r * r;
    if (d <= 0.0 || den <= 1e-4 * d * d) {
        return centreView + vec3<f32>(corner * r * 1.5, 0.0);
    }
    let root_x = r * sqrt(max(centreView.x * centreView.x + den, 0.0));
    let root_y = r * sqrt(max(centreView.y * centreView.y + den, 0.0));
    // A hair beyond the tangents, so a pixel centre on the silhouette is
    // never left outside by rounding.
    let grow = 1.005;
    let sx = (centreView.x * d + corner.x * root_x * grow) / den;
    let sy = (centreView.y * d + corner.y * root_y * grow) / den;
    return vec3<f32>(sx * d, sy * d, centreView.z);
}

//: How many section planes are live: `clipInfo.x`'s low four bits. Bit 4
//: says the cut faces are capped (PRD-128 WP9, `section_caps`).
fn clip_count() -> i32 {
    return i32(u.clipInfo.x) & 15;
}

fn section_caps() -> bool {
    return (i32(u.clipInfo.x) & 16) != 0 && clip_count() > 0;
}

//: Where along the ray ``origin + t dir`` the interval [t_in, t_out] -- a
//: convex primitive's inside -- first enters the kept side of every live
//: section plane. ``plane`` is the plane that decided it (-1: the primitive's
//: own surface, t_in); ``ok`` false when the planes leave nothing of it.
struct SectionCut {
    t     : f32,
    plane : i32,
    ok    : bool,
};

fn section_cut(origin : vec3<f32>, dir : vec3<f32>, t_in : f32, t_out : f32) -> SectionCut {
    var out : SectionCut;
    out.ok = false;
    out.plane = -1;
    var lo = t_in;
    var hi = t_out;
    let count = clip_count();
    for (var i = 0; i < CLIP_MAX; i = i + 1) {
        if (i >= count) {
            break;
        }
        let plane = u.clipPlanes[i];
        let a = dot(origin, plane.xyz) + plane.w;
        let b = dot(dir, plane.xyz);
        if (abs(b) < 1e-12) {
            if (a < 0.0) {
                return out;
            }
            continue;
        }
        let tp = -a / b;
        if (b > 0.0) {
            if (tp > lo) {
                lo = tp;
                out.plane = i;
            }
        } else {
            hi = min(hi, tp);
        }
    }
    if (lo > hi) {
        return out;
    }
    out.t = lo;
    out.ok = true;
    return out;
}

//: The eye ray through a view-space point: (origin, direction). Parallel rays
//: through the point when the projection is orthographic.
struct EyeRay {
    origin : vec3<f32>,
    dir    : vec3<f32>,
};

fn eye_ray(through : vec3<f32>) -> EyeRay {
    var r : EyeRay;
    if (u.proj[2][3] == 0.0) {
        r.origin = vec3<f32>(through.xy, 0.0);
        r.dir = vec3<f32>(0.0, 0.0, -1.0);
    } else {
        r.origin = vec3<f32>(0.0);
        r.dir = normalize(through);
    }
    return r;
}

//: True when any live section plane cuts this fragment away.
fn clipped(viewPos : vec3<f32>) -> bool {
    let count = clip_count();
    if (count <= 0) {
        return false;
    }
    for (var i = 0; i < CLIP_MAX; i = i + 1) {
        if (i >= count) {
            break;
        }
        let plane = u.clipPlanes[i];
        if (dot(viewPos, plane.xyz) + plane.w < 0.0) {
            return true;
        }
    }
    return false;
}
@group(0) @binding(0) var<uniform> u : Uniforms;

//: What every pipeline hands the fragment stage. Impostors fill it from a
//: ray-sphere intersection rather than from interpolated vertex attributes,
//: which is the whole of their difference -- the shading downstream is identical.
struct Surface {
    colour    : vec4<f32>,
    normal    : vec3<f32>,
    viewPos   : vec3<f32>,
    occlusion : f32,
};

fn shade(s: Surface, frontFacing: bool) -> vec4<f32> {
    // Volume-image slices are emission, not a surface: no lighting, no rim, no
    // reflection, no transparency curve -- their per-vertex alpha *is* the
    // transfer function and reshaping it would change what the data says. Only
    // the depth cue still applies, so a slab deep in a big scene fades like
    // everything else. The flag rides in `u.gauss.w` because the slot was
    // spare and every pipeline already binds this block.
    if (u.gauss.w > 0.5) {
        var vis_unlit = 1.0;
        if (u.surface.w > 0.0) {
            vis_unlit = clamp((u.fogColor.w + s.viewPos.z) * u.surface.w, 0.0, 1.0);
        }
        let col = mix(u.fogColor.rgb, s.colour.rgb, vis_unlit);
        return vec4<f32>(col, s.colour.a * u.flags.y);
    }

    var n = normalize(s.normal);
    // Two-sided lighting flips toward the *viewer*, not the light: flipping
    // toward the light darkens a front face lit only by the fill light, and the
    // point of the setting is to make the inside of a transparent shell visible.
    if (u.flags.x > 0.5 && !frontFacing) {
        n = -n;
    }

    let viewDir = normalize(-s.viewPos);
    let l       = normalize(u.lightDir.xyz);
    var lambert = max(dot(n, l), 0.0);
    var fillLam = max(dot(n, normalize(u.fillLightDir.xyz)), 0.0);
    // **Cel shading**: the same light rig, sampled at a few levels instead of
    // continuously. `clipInfo.y` is how many, 0 for the smooth original.
    //
    // Banded here, on the cosines, rather than on the weighted sum below: the
    // key and fill together already exceed one over most of a lit surface, so
    // quantising the sum lands every one of those pixels in the top band and
    // the picture comes back almost unchanged.
    let bands = floor(u.clipInfo.y);
    if (bands >= 2.0) {
        lambert = floor(lambert * bands + 0.5) / bands;
        fillLam = floor(fillLam * bands + 0.5) / bands;
    }

    var spec = 0.0;
    if (lambert > 0.0) {
        let r = reflect(-l, n);
        spec = pow(max(dot(viewDir, r), 0.0), u.surface.x) * u.intensities.w;
        // A toon highlight is a shape, not a falloff.
        if (bands >= 2.0) {
            spec = select(0.0, u.intensities.w, spec > u.intensities.w * 0.35);
        }
    }

    let baseColor = s.colour.rgb;
    let alpha     = s.colour.a * u.flags.y;
    // Floored, not linear: occlusion is already in `baseColor`, so damping these
    // by the same factor counts it twice and drives crevices to solid black.
    let exposure  = mix(0.35, 1.0, clamp(1.0 - s.occlusion, 0.0, 1.0));
    // A translucent sheet is not a mirror. Reflection, rim and specular are
    // surface effects, and a stack of sheets accumulates white until a coloured
    // jelly reads as milk.
    let sheet     = mix(0.3, 1.0, clamp(alpha, 0.0, 1.0));

    let ambientCoeff = clamp(u.intensities.z, 0.0, 1.0);
    // Per channel, so a coloured key or fill tints what it lights; with white
    // lights every channel is the old scalar sum.
    let litWeight    = clamp(u.intensities.x * lambert * u.keyColour.rgb
                             + u.intensities.y * fillLam * u.fillColour.rgb,
                             vec3<f32>(0.0), vec3<f32>(1.0));
    let ambient      = ambientCoeff * 0.7 * exposure;
    let diffuse      = (1.0 - ambient) * litWeight * u.material.x;
    var shaded       = baseColor * (ambient * u.ambientColour.rgb * u.material.y + diffuse);

    let rim = pow(clamp(1.0 - dot(n, viewDir), 0.0, 1.0), u.surface.z);
    shaded += baseColor * rim * u.surface.y * exposure * sheet;

    // Procedural environment reflection (a fake matcap), as in GL.
    let R         = reflect(-viewDir, n);
    let skyCol    = vec3<f32>(0.5, 0.7, 1.0);
    let groundCol = vec3<f32>(0.05, 0.05, 0.1);
    var env       = mix(groundCol, skyCol, smoothstep(-0.2, 0.4, R.y));
    let sunDir    = normalize(vec3<f32>(0.5, 1.0, 0.5));
    let sun       = pow(max(0.0, dot(R, sunDir)), max(10.0, u.surface.x));
    env += vec3<f32>(1.5) * sun;

    // Blended by Fresnel and *mixed*, not added at a flat fraction. Face-on the
    // reflection is barely there and at grazing angles it takes over, which is
    // what makes a ribbon read as a solid with an edge rather than as a shape
    // with a uniform sheen laid over it. Adding a constant 10 % instead lifts
    // the whole surface by the same amount, which is exactly what a flat
    // fraction cannot distinguish from raising the ambient term.
    let fresnel    = pow(clamp(1.0 - dot(n, viewDir), 0.0, 1.0), 2.5);
    let reflectMul = clamp(u.intensities.w * (0.1 + 0.6 * fresnel), 0.0, 1.0)
                     * exposure * sheet;
    var finalColor = mix(shaded, env, reflectMul);

    finalColor += vec3<f32>(spec) * u.keyColour.rgb * exposure * sheet;

    // PyMOL's fog is a linear *visibility* between two planes, not an
    // exponential in distance, so `fog_start` means the same here as it does in
    // the ray tracer and in PyMOL. `viewPos.z` is negative in front of the
    // camera, so `fogEnd + z` is how far short of the back plane this fragment
    // is. A scale of 0 is how the host says the cue is off -- the same signal
    // the GL shader tests, so neither backend needs a sentinel distance.
    var vis = 1.0;
    if (u.surface.w > 0.0) {
        vis = clamp((u.fogColor.w + s.viewPos.z) * u.surface.w, 0.0, 1.0);
    }
    let out = mix(u.fogColor.rgb, finalColor, vis);

    // Transparency is a *curve*, not the alpha the caller asked for. The edge of
    // a jelly is more opaque than its middle, and the boost stays proportional
    // to the alpha asked for: a flat addition at the edges saturates a metaball,
    // which is nearly all edge, so 0.3 and 0.6 render indistinguishably and the
    // knob stops working. Passing the alpha straight through instead -- which is
    // what this shader did -- makes a surface at `transparency 0.5` render
    // almost solid, because face-on the curve is 0.55 of it.
    var finalAlpha = alpha;
    if (finalAlpha < 0.99) {
        let a = finalAlpha;
        // The rim's boost is scaled by `a`: a flat `(1 - a) * 0.55` drew a
        // surface asked for at 0.02 with a 0.56-opaque outline, so a host could
        // not fade a volume (the selected one of eleven stood out from nothing).
        finalAlpha = mix(a * 0.55, a + (1.0 - a) * 0.55 * a, fresnel);
    }
    // Highlights are opaque -- a glint on wet glass hides what is behind it --
    // but scaled by the room left, or a glossy material simply is not
    // transparent. `spec` and `sun` are radiance terms and are not bounded by 1;
    // feeding them in unclamped drove a nominally 0.35-opaque surface to ~0.85.
    let glint = clamp(spec + sun, 0.0, 1.0) * 0.25 * (1.0 - finalAlpha);
    return vec4<f32>(out, clamp(finalAlpha + glint, 0.0, 1.0));
}

// The ray from the eye through a point of the quad, and where it first meets
// the sphere. `ok` is false outside the sphere and when the eye is inside it.
struct ImpostorHit {
    hit : vec3<f32>,
    // `hit - centre`, formed without the subtraction (see `impostor_hit`).
    rel : vec3<f32>,
    ok  : bool,
};

fn impostor_hit(cornerView : vec3<f32>, centreView : vec3<f32>, radiusView : f32) -> ImpostorHit {
    var out : ImpostorHit;
    out.ok = false;
    if (u.proj[2][3] == 0.0) {
        // Orthographic: the rays are parallel to -z, through the quad point.
        // This used to take the perspective ray from the origin here too, so
        // an orthoscopic view drew every sphere with a perspective silhouette
        // -- 3% too large at the default framing, and wrong in shape off axis
        // (PRD-128 WP3 found it when the quad became the exact rectangle).
        let flat = cornerView.xy - centreView.xy;
        let disc_o = radiusView * radiusView - dot(flat, flat);
        if (disc_o < 0.0) {
            return out;
        }
        out.rel = vec3<f32>(flat, sqrt(disc_o));
        out.hit = centreView + out.rel;
        out.ok = true;
        return out;
    }
    // The ray from the eye through this fragment, in view space. The eye is the
    // origin there, so the ray direction is the fragment's own position.
    let dir = normalize(cornerView);
    // The discriminant from the ray's closest approach to the centre, not as
    // `b*b - c`: with the centre thousands of units away that difference of
    // two ~1e8 numbers left the 400 it was after (a 20-unit bead) at the
    // mercy of float rounding, and a distant bead's shading along its rim
    // was noise -- two renders of one pixel disagreed by up to 140/255
    // (PRD-128 WP2 found it: the visibility-buffer resolve is a second
    // render). `centre - dir * tc` is the perpendicular offset, small and
    // accurately formed.
    let tc  = dot(centreView, dir);
    let off = centreView - dir * tc;
    let disc = radiusView * radiusView - dot(off, off);
    let b   = -tc;
    // Outside the sphere: the corner of the quad that is not the sphere.
    if (disc < 0.0) {
        return out;
    }
    let root = sqrt(disc);
    let t = -b - root;
    // The camera is inside this sphere. Dropping the fragment is right -- the
    // near cap would otherwise fill the screen.
    if (t <= 0.0) {
        return out;
    }
    out.hit = dir * t;
    // hit - centre = dir * (tc - root) - centre = -off - dir * root: the
    // surface offset, and so the normal, without cancelling two large
    // positions against each other.
    out.rel = -off - dir * root;
    out.ok = true;
    return out;
}

//: A sphere's visible surface under the section planes: its
//: own front hit where that is kept; where it is cut away and the cut faces
//: are capped, the disc the plane cuts out of it -- so a cut through a
//: space-fill model reads as solid rather than hollow. ``normal`` faces the
//: viewer (the plane's, on a cap).
struct SphereSurface {
    hit    : vec3<f32>,
    normal : vec3<f32>,
    ok     : bool,
    cap    : bool,
};

fn sphere_surface(cornerView : vec3<f32>, centreView : vec3<f32>, radiusView : f32) -> SphereSurface {
    var out : SphereSurface;
    out.ok = false;
    out.cap = false;
    let h = impostor_hit(cornerView, centreView, radiusView);
    if (!h.ok) {
        return out;
    }
    if (!clipped(h.hit)) {
        out.hit = h.hit;
        out.normal = h.rel / max(radiusView, 1e-6);
        out.ok = true;
        return out;
    }
    if (!section_caps()) {
        return out;
    }
    let ray = eye_ray(cornerView);
    let t_in = dot(h.hit - ray.origin, ray.dir);
    // The far side of the sphere along this ray: as far past the closest
    // approach as the near side is before it.
    let t_out = 2.0 * dot(centreView - ray.origin, ray.dir) - t_in;
    let cut = section_cut(ray.origin, ray.dir, t_in, t_out);
    if (!cut.ok || cut.plane < 0) {
        return out;
    }
    out.hit = ray.origin + ray.dir * cut.t;
    out.normal = -u.clipPlanes[cut.plane].xyz;
    out.ok = true;
    out.cap = true;
    return out;
}

// The lit colour of a sphere at `hit` -- one function for the forward path and
// the visibility-buffer resolve, so the two cannot drift.
fn impostor_colour(hit : vec3<f32>, normal : vec3<f32>,
                 colour : vec4<f32>, occlusion : f32) -> vec4<f32> {
    var s : Surface;
    s.colour    = colour;
    s.normal    = normal;
    s.viewPos   = hit;
    s.occlusion = occlusion;
    return shade(s, true);
}

//: Flat colour with the depth cue applied, for geometry that has no surface to
//: light: lines, and the dot glyphs. Lighting a line by an interpolated normal
//: is worse than not lighting it -- the normal is whatever the builder left in
//: the array -- but a line still has to sit in the same fog as everything else,
//: or a wireframe floats in front of the molecule it belongs to.
fn shade_unlit(colour: vec4<f32>, viewPos: vec3<f32>) -> vec4<f32> {
    var vis = 1.0;
    if (u.surface.w > 0.0) {
        vis = clamp((u.fogColor.w + viewPos.z) * u.surface.w, 0.0, 1.0);
    }
    let alpha = colour.a * u.flags.y;
    return vec4<f32>(mix(u.fogColor.rgb, colour.rgb, vis), alpha);
}

// ---- PRD-128 WP2: the visibility buffer's shared vocabulary -------------------
//
// Ids: `(object + 1) << 24 | bit 23 | row`. Bit 23 is the GPU cull's phase for
// a sphere and the far half (end colour) for a cylinder; a mesh writes row 0.
// Bit 31 is reserved for the selection (`VIS_SELECTED_BIT`), which only the
// halo reads.
const VIS_OBJECT_MASK : u32 = 0x7F000000u;
const VIS_PHASE_BIT   : u32 = 0x00800000u;
const VIS_INDEX_MASK  : u32 = 0x007FFFFFu;
const VIS_SELECTED_BIT : u32 = 0x80000000u;

struct ResolveFrame {
    // The scene viewport in target pixels (x, y, w, h).
    viewport : vec4<f32>,
};

// The normal travels with the id (octahedral, two snorm16): the resolve's
// own ray cannot reproduce the rasteriser's interpolated one to the last bit,
// and at the rim of a bead a few pixels wide the last bits are the normal.
// With it carried, the resolve differs from the forward shading only through
// the hit position (fog, view direction), which is smooth.
struct VisOut {
    @location(0) id : vec2<u32>,
    @builtin(frag_depth) depth : f32,
};

fn oct_wrap(v : vec2<f32>) -> vec2<f32> {
    return (vec2<f32>(1.0) - abs(v.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), v >= vec2<f32>(0.0));
}

// Two snorm16 in a u32, by hand: the builtin `pack2x16snorm` returned 0 for
// every input on the development Mac (wgpu-native 0.32 / Metal), measured.
fn pack_snorm16x2(v : vec2<f32>) -> u32 {
    let q = vec2<i32>(round(clamp(v, vec2<f32>(-1.0), vec2<f32>(1.0)) * 32767.0));
    return (bitcast<u32>(q.x) & 0xFFFFu) | ((bitcast<u32>(q.y) & 0xFFFFu) << 16u);
}

fn unpack_snorm16x2(bits : u32) -> vec2<f32> {
    let x = bitcast<i32>(bits << 16u) >> 16u;
    let y = bitcast<i32>(bits) >> 16u;
    return clamp(vec2<f32>(f32(x), f32(y)) / 32767.0, vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn oct_encode(n : vec3<f32>) -> u32 {
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) {
        p = oct_wrap(p);
    }
    return pack_snorm16x2(p);
}

fn oct_decode(bits : u32) -> vec3<f32> {
    let p = unpack_snorm16x2(bits);
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let xy = oct_wrap(n.xy);
        n = vec3<f32>(xy, n.z);
    }
    return normalize(n);
}


//: The point on this pixel's ray at view depth `z` -- what a forward
//: impostor's interpolated quad point is at the pixel centre. Solved from the
//: projection's own rows rather than through its inverse (see the sphere
//: resolve in `impostor.wgsl`, where the inverse lost a bead's rim).
fn vis_ray_point(pos : vec2<f32>, viewport : vec4<f32>, z : f32) -> vec3<f32> {
    let ndc = vec2<f32>((pos.x - viewport.x) / viewport.z * 2.0 - 1.0,
                        1.0 - (pos.y - viewport.y) / viewport.w * 2.0);
    let P = u.proj;
    let w = P[2][3] * z + P[3][3];
    return vec3<f32>((ndc.x * w - P[2][0] * z - P[3][0]) / P[0][0],
                     (ndc.y * w - P[2][1] * z - P[3][1]) / P[1][1],
                     z);
}

//: The view-space depth of a depth-buffer value, from the projection's rows.
fn vis_view_z(depth : f32) -> f32 {
    let P = u.proj;
    // depth = (P22 z + P32) / (P23 z + P33)
    return (P[3][2] - depth * P[3][3]) / (depth * P[2][3] - P[2][2]);
}

// ---- PRD-128 WP8: weighted blended order-independent transparency -------------
//
// McGuire & Bavoil, "Weighted Blended Order-Independent Transparency" (JCGT
// 2013): every translucent fragment adds its premultiplied colour, weighted by
// a function of depth, into an accumulation target and multiplies (1 - alpha)
// into a revealage target; one composite divides the first by its weight and
// lays it over the opaque frame by the second (`render/oit.py`). Sums and
// products commute, so the picture does not depend on draw order.
//
// The weight is the paper's equation (10), `alpha * max(1e-2, 3e3 (1 - d)^3)`,
// with d the fragment's view depth over the scene's far edge
// (`u.clipInfo.w` = 1 / (distance + radius)), linear rather than the
// reversed-Z buffer value, whose range is spent near the eye.
struct OitOut {
    @location(0) accum  : vec4<f32>,
    @location(1) reveal : vec4<f32>,
};

fn oit_out(colour : vec4<f32>, viewPos : vec3<f32>) -> OitOut {
    let a = clamp(colour.a, 0.0, 1.0);
    let d = clamp(-viewPos.z * u.clipInfo.w, 0.0, 1.0);
    let w = a * max(1e-2, 3e3 * pow(1.0 - d, 3.0));
    var out : OitOut;
    out.accum = vec4<f32>(colour.rgb * a, a) * w;
    out.reveal = vec4<f32>(a);
    return out;
}
