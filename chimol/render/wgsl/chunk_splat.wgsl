// The `.chm.pto` chunk row, drawn as a Gaussian splat instead of a sphere.
//
// Why a second way to draw the same bytes
// ---------------------------------------
// A level change is only seamless if the two levels *compose*. Impostor
// spheres do not: they are opaque, so a chunk and the children replacing it
// compete for the pixel, and every attempt to share it has failed in a
// different way. Weighting alpha and blending washes the model out and depends
// on submission order, so it smears under rotation. Spending the handover as a
// stochastic dither keeps every sphere opaque and order-free, but a 31 A
// Gaussian and the 7 A atoms it stands for do not cover the same pixels, so
// the partition leaves holes and the interior shows through -- near-white on
// the mushroom membrane fell from 76.3% to 60.6%.
//
// Splats compose by construction. The contributions are summed into an
// offscreen field with `one, one` blending (`_ADDITIVE`, see `wgpu_backend`),
// so a parent at weight w and its children at 1-w add up to exactly one
// region's worth of density, in any order, with no dither and no holes. That
// is the whole reason for this file: it is the same accumulation
// `gauss_splat.wgsl` does for scene objects, reading the streaming row instead
// of a fat per-atom instance -- twelve bytes off disk rather than thirty-six
// built in memory.
//
//   offset 0   sint16x4   position delta xyz, w = radius across [r_min, r_max]
//   offset 8   unorm8x4   rgba colour
//
// Decoded exactly as `chunk_impostor.wgsl` decodes it, against `u.meshAnchor`
// and `u.chunkRange`, so one container feeds both paths and a switch between
// them is a switch of pipeline and nothing else.
//
// One primitive, two rows
// -----------------------
// A leaf row is a sphere and a coarse row is an ellipsoid, and both are drawn
// here as **one anisotropic Gaussian**: three axes and three sigmas, with the
// leaf's three equal. The leaf could be done with a scalar radius and was, and
// the coarse row was then drawn isotropically at its *mean* sigma -- which is
// the whole of a bug that read as a level-dependent fuzzy rim. A chunk that is
// a flat slab of atoms has sigmas like (40, 40, 6); its mean is 29, so the
// stand-in was drawn a third of the size of the region it stands for in two
// directions out of three, the stand-ins stopped touching, and the model came
// apart into a grid of dots at 13.4% holes on the whole-model view. The row
// carries the anisotropy. This draws it.

//: Where the Gaussian is cut, in sigmas. `gauss_splat.wgsl`'s reasoning: past
//: 2.5 the remaining density is under 1% of the peak, and the quad has to stay
//: small because a container draws millions of these.
const SPLAT_CUTOFF : f32 = 1.6;

//: How far a coarse stand-in reaches, in sigmas of the cell it replaces.
//:
//: `chunk_gauss.wgsl` uses the same number for the same reason: a cell filled
//: uniformly has sigma ~ h/3.5, so the Gaussian has to be stretched to cover
//: the cell rather than the second moment of it. An atom row is a real sphere
//: of a real radius and gets no such factor.
const SPLAT_GAUSS_REACH : f32 = 1.9;

//: What a coarse stand-in's density is multiplied by.
//:
//: Stretching a stand-in to cover its cell (`SPLAT_GAUSS_REACH`) spreads the
//: same peak over a much larger area, so a level of them sums to less density
//: than the atoms it replaces -- and the iso cut then eats the gaps between
//: them: a quarter of the model's pixels went missing on the whole-model view
//: at the level where stand-ins first take over. One stand-in stands for
//: eight children, and eight is what it takes: at 2.5 a tenth of the
//: whole-model view is still missing, at 8 it is 2%.
const SPLAT_GAUSS_GAIN : f32 = 8.0;

//: How wide an atom's Gaussian is against its van der Waals radius.
//:
//: At 1.0 a splat falls to 0.13 of its peak at the atom's own surface, so two
//: touching atoms only reach 0.27 between them -- under the iso level, and the
//: membrane came out as a sheet of separate scales with a dark groove around
//: every lipid. Widening the Gaussian is what makes neighbouring atoms *one*
//: surface, which is the whole difference between a field of splats and a
//: heap of spheres.
//:
//: 1.3 measured: the membrane stops being a sheet of scales with a groove
//: around every lipid and becomes one surface, and the proteins on it read as
//: molecular surfaces rather than heaps of caps. Past ~1.6 they fatten and
//: start to grow their own shadow rims again.
const SPLAT_ATOM_SIGMA : f32 = 1.0;

//: The smallest a splat may be drawn, in texels of the accumulation field.
//:
//: A lattice of splats narrower than a texel is sampled once per texel, and
//: what comes back is the beat between the two -- the herringbone weave the
//: membrane shows at arm's length, which is in the *normal* rather than the
//: density and no amount of smoothing afterwards removes, because the
//: information was lost when the field was written. So a splat under a texel
//: is widened to one and its density scaled down by the area it gained, which
//: keeps the total it contributes the same: that is the 2D Mip filter of
//: Mip-Splatting (arXiv:2311.16493), and `chunk_gauss.wgsl` already carries
//: the same rule for the same reason.
const SPLAT_MIN_PX : f32 = 1.0;

//: Widen a splat to the sampling floor, and return what its density owes for
//: the area: `(sigma, weight)`.
fn splat_floor(sigma : f32, eye_depth : f32) -> vec2<f32> {
    let floor_world = SPLAT_MIN_PX * eye_depth / max(u.flags.z, 1e-6);
    let widened = max(sigma, floor_world);
    return vec2<f32>(widened, clamp((sigma * sigma) / (widened * widened), 0.0, 1.0));
}

struct ChunkSplatIn {
    @location(0) dpos   : vec4<i32>,   // sint16x4: xyz delta, w radius
    @location(1) colour : vec4<f32>,   // unorm8x4, hardware-normalised
};

struct ChunkSplatOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) colour : vec4<f32>,
    // The map that takes a view-space point to the Gaussian's own frame, where
    // it is the unit sphere, as three rows (axis / sigma) -- `chunk_gauss.wgsl`
    // carries the same three for the same reason. Flat: constant per splat.
    @location(1) @interpolate(flat) axisX : vec3<f32>,
    @location(2) @interpolate(flat) axisY : vec3<f32>,
    @location(3) @interpolate(flat) axisZ : vec3<f32>,
    @location(4) @interpolate(flat) centreView : vec3<f32>,
    //: The corner, in view space: the ray this fragment looks along, and what
    //: the section planes are tested against.
    @location(5) viewPos : vec3<f32>,
    @location(6) @interpolate(flat) depthView : f32,
    //: Where in its own quad this fragment is, scaled so that its squared
    //: length is the distance from the centre in reaches. The isotropic path
    //: needs nothing else, and asking it to intersect a general ellipsoid
    //: instead cost 67 -> 159 ms a frame on the mushroom: a leaf chunk is
    //: where the overdraw is, and a leaf is a sphere.
    @location(8) local : vec2<f32>,
    //: One sigma along the line of sight, in view units -- what the slab and
    //: the prepass push are measured in. For a sphere it is the radius; for a
    //: flat ellipsoid seen face-on it is the *thin* axis, which is what makes
    //: the slab follow the shape instead of its bounding sphere.
    @location(7) @interpolate(flat) rayScale : f32,
    //: What this splat's density is scaled by. One, except where the splat had
    //: to be widened to the sampling floor -- see `SPLAT_MIN_PX`.
    @location(9) @interpolate(flat) weight : f32,
    //: What a stand-in's density owes for standing in; one for an atom.
    @location(10) @interpolate(flat) gain : f32,
};

struct ChunkSplatTargets {
    @location(0) field : vec4<f32>,
    @location(1) depth : vec4<f32>,
    //: The splat's own surface normal, density-weighted. See
    //: `_GAUSS_NORMAL_FORMAT`: shading from *this* rather than from the
    //: gradient of the depth field is what gives the picture its shape back.
    @location(2) normal : vec4<f32>,
};

//: The quad and the frame, shared by both rows: only the sigmas and the
//: orientation differ between an atom and a stand-in.
fn splat_out(corner : vec2<f32>, centreView : vec3<f32>, colour : vec4<f32>,
             sigma_in : vec3<f32>, axes : mat3x3<f32>, grow : bool) -> ChunkSplatOut {
    let sigma_raw = sigma_in;
    var out : ChunkSplatOut;
    out.colour = colour;
    out.centreView = centreView;
    // Widened per axis against the same floor, so a stand-in seen edge-on
    // does not thin to nothing between two texels either.
    let eye = max(-centreView.z, 1e-6);
    let sx = splat_floor(sigma_raw.x, eye);
    let sy = splat_floor(sigma_raw.y, eye);
    let sz = splat_floor(sigma_raw.z, eye);
    let sigma = vec3<f32>(sx.x, sy.x, sz.x);
    out.weight = sx.y * sy.y * sz.y;
    out.gain = select(1.0, SPLAT_GAUSS_GAIN, grow);
    out.axisX = axes[0] / max(sigma.x, 1e-6);
    out.axisY = axes[1] / max(sigma.y, 1e-6);
    out.axisZ = axes[2] / max(sigma.z, 1e-6);

    // A splat behind the eye contributes nothing, and the quad that would
    // stand for it is unbounded -- the same trap the impostor path fell into.
    let eye_depth = -centreView.z;
    if (eye_depth <= 0.0) {
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.colour = vec4<f32>(0.0);
        out.viewPos = centreView;
        out.depthView = 0.0;
        out.rayScale = max(sigma.x, max(sigma.y, sigma.z));
        out.local = vec2<f32>(2.0, 2.0);
        out.weight = 0.0;
        out.gain = 1.0;
        return out;
    }

    // How thick the Gaussian is along the line of sight: `|M d| = 1 / sigma`
    // in that direction, so one sigma is its reciprocal.
    let toward = normalize(centreView);
    let along = vec3<f32>(dot(out.axisX, toward), dot(out.axisY, toward),
                          dot(out.axisZ, toward));
    out.rayScale = inverseSqrt(max(dot(along, along), 1e-12));

    // A sphere of the largest sigma bounds the ellipsoid, and is bounded the
    // way the atom impostor bounds its own: one factor of the off-axis term
    // and the silhouette's own growth, never two -- squaring it made an
    // off-axis quad hundreds of times too large, and at that size the fragment
    // maths goes NaN and paints streaks (see `chunk_impostor.wgsl`).
    let reach = max(sigma.x, max(sigma.y, sigma.z)) * SPLAT_CUTOFF;
    let dist2 = dot(centreView, centreView);
    let axis = min(length(centreView) / eye_depth, 3.0);
    let widen = inverseSqrt(max(1.0 - reach * reach / max(dist2, 1e-8), 1e-4));
    // A stand-in is large on screen and its fringe is where two levels meet,
    // so it gets the impostor's off-axis growth. An atom is a handful of
    // pixels and 2.5 sigma of it is already nothing, so it does not -- and a
    // quad is fragments, of which a leaf chunk draws a great many.
    let spread = select(1.0, axis * widen, grow);
    let corner_view = centreView + vec3<f32>(corner * reach * spread, 0.0);

    out.local = corner * spread;
    out.clip = u.proj * vec4<f32>(corner_view, 1.0);
    out.viewPos = corner_view;
    out.depthView = eye_depth;
    return out;
}

//: The six corners of the quad, as a triangle pair.
fn splat_corner(vertexIndex : u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    return corners[vertexIndex];
}

//: The view-space rotation block, which every splat shares this draw.
fn splat_camera() -> mat3x3<f32> {
    return mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
}

//: The atom row: a sphere, which is an ellipsoid with three equal sigmas --
//: and which therefore needs none of the frame an ellipsoid does.
//:
//: Written out rather than routed through `splat_out` because this is the hot
//: one: a leaf chunk is millions of rows, six vertices each, and the general
//: path spends a `normalize`, three dots and an `inverseSqrt` per vertex
//: working out a sigma along the ray that for a sphere is just the radius.
fn splat_atom(vertexIndex : u32, inst: ChunkSplatIn) -> ChunkSplatOut {
    let centre = u.meshAnchor.xyz + placed(vec3<f32>(inst.dpos.xyz) * u.meshAnchor.w);
    let centreView = (u.view * vec4<f32>(centre, 1.0)).xyz;
    let radius = (u.chunkRange.x
        + f32(inst.dpos.w) * (1.0 / 32767.0) * u.chunkRange.y) * SPLAT_ATOM_SIGMA;
    let corner = splat_corner(vertexIndex);

    var out : ChunkSplatOut;
    out.colour = inst.colour;
    out.centreView = centreView;
    let sized = splat_floor(radius, max(-centreView.z, 1e-6));
    out.rayScale = sized.x;
    out.weight = sized.y;
    out.gain = 1.0;
    // The ellipsoid frame is only read by the anisotropic fragment path, which
    // an atom never takes; it still has to be *something*, since a varying
    // that is never written is undefined.
    out.axisX = vec3<f32>(0.0);
    out.axisY = vec3<f32>(0.0);
    out.axisZ = vec3<f32>(0.0);

    let eye_depth = -centreView.z;
    if (eye_depth <= 0.0) {
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.colour = vec4<f32>(0.0);
        out.viewPos = centreView;
        out.depthView = 0.0;
        out.local = vec2<f32>(2.0, 2.0);
        out.weight = 0.0;
        out.gain = 1.0;
        return out;
    }
    let reach = sized.x * SPLAT_CUTOFF;
    let corner_view = centreView + vec3<f32>(corner * reach, 0.0);
    out.local = corner;
    out.clip = u.proj * vec4<f32>(corner_view, 1.0);
    out.viewPos = corner_view;
    out.depthView = eye_depth;
    return out;
}

//: The **coarse** row: 24 bytes, one anisotropic Gaussian per eight children.
//:
//: A cut through the level tree names coarse chunks wherever a region is small
//: on screen, and the finer ones under them are then *not* in the cut. Skipping
//: these left exactly those regions undrawn -- black holes through the model,
//: which is how it was reported.
struct ChunkGaussIn {
    @location(0) dpos   : vec4<i32>,   // sint16x4: xyz delta, w occlusion
    @location(1) colour : vec4<f32>,   // unorm8x4
    @location(2) scale  : vec4<f32>,   // unorm16x4: sigma xyz, w opacity
    @location(3) rot    : vec4<f32>,   // snorm8x4: orientation quaternion
};

fn splat_gauss(vertexIndex : u32, inst: ChunkGaussIn) -> ChunkSplatOut {
    let centre = u.meshAnchor.xyz + placed(vec3<f32>(inst.dpos.xyz) * u.meshAnchor.w);
    let centreView = (u.view * vec4<f32>(centre, 1.0)).xyz;
    // `chunkRange` carries the sigma range for a Gaussian chunk, the way it
    // carries the radius range for an atom one.
    let sigma = (u.chunkRange.x + inst.scale.xyz * u.chunkRange.y)
        * SPLAT_GAUSS_REACH;

    let q = normalize(inst.rot);
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
        vec3<f32>(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
        vec3<f32>(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)),
    );
    return splat_out(splat_corner(vertexIndex), centreView, inst.colour,
                     sigma, splat_camera() * rotation, true);
}

//: The **data** Gaussian: a `.smlm.pto` leaf, drawn as its own EWA footprint.
//:
//: A localization is not a stand-in for anything; it is data with a
//: precision, so the falloff is the honest gaussian `exp(-q^2/2)` -- sigma
//: means sigma -- and the footprint is the gaussian's own **2-D projection**
//: (Zwicker's EWA: the view-space covariance of the world-frame gaussian,
//: pushed through the projection Jacobian), evaluated as a quadratic form in
//: the quad's coordinates. That is both more correct and much cheaper than
//: the ray-ellipsoid the surface path pays for: the leaf's orientation is
//: the data frame (identity), so no quaternion, no ray intersection, and
//: the depth/normal targets are left unwritten -- nothing shades a cloud as
//: a surface.
//:
//: The rim fades out over the last band instead of a hard discard: a
//: localization image is smooth by construction, and a cut circle at 1.6
//! sigma was visible as rings around every dim emitter.
const SPLAT_DATA_CUTOFF : f32 = 2.1;
const SPLAT_DATA_FADE : f32 = 0.5;

struct SmlmOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) @interpolate(flat) colour : vec4<f32>,
    // The inverse covariance of the projected footprint, pre-scaled to quad
    // coordinates: q2 = A x^2 + 2 B x y + C y^2.
    @location(1) @interpolate(flat) formA : f32,
    @location(2) @interpolate(flat) formB : f32,
    @location(3) @interpolate(flat) formC : f32,
    // Peak opacity (photons -> brightness) and the min-blur compensation.
    @location(4) @interpolate(flat) gain : f32,
    @location(5) @interpolate(flat) weight : f32,
    @location(6) local : vec2<f32>,
    @location(7) viewPos : vec3<f32>,
};

@vertex
fn vs_smlm(@builtin(vertex_index) vertexIndex : u32,
           inst: ChunkGaussIn) -> SmlmOut {
    let corner = splat_corner(vertexIndex);
    let centre = u.meshAnchor.xyz + placed(vec3<f32>(inst.dpos.xyz) * u.meshAnchor.w);
    let centreView = (u.view * vec4<f32>(centre, 1.0)).xyz;
    let sigma = u.chunkRange.x + inst.scale.xyz * u.chunkRange.y;

    var out : SmlmOut;
    let eye_depth = -centreView.z;
    if (eye_depth <= 0.0) {
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.colour = vec4<f32>(0.0);
        out.formA = 1.0; out.formB = 0.0; out.formC = 1.0;
        out.gain = 0.0; out.weight = 0.0;
        out.local = vec2<f32>(2.0, 2.0);
        out.viewPos = centreView;
        return out;
    }

    // The world-frame covariance (a diagonal -- the leaf carries no
    // orientation), rotated into view space: `colj` is the view-space
    // direction of world axis j (the view matrix's rows), and
    // Sigma_v(i, j) = sum_k s2_k * colk[i] * colk[j]. Only the five
    // entries the projection needs are computed.
    let col0 = u.view[0].xyz;
    let col1 = u.view[1].xyz;
    let col2 = u.view[2].xyz;
    let s2 = sigma * sigma;
    let sxx = s2.x * col0.x * col0.x + s2.y * col1.x * col1.x + s2.z * col2.x * col2.x;
    let syy = s2.x * col0.y * col0.y + s2.y * col1.y * col1.y + s2.z * col2.y * col2.y;
    let sxy = s2.x * col0.x * col0.y + s2.y * col1.x * col1.y + s2.z * col2.x * col2.y;
    let sxz = s2.x * col0.x * col0.z + s2.y * col1.x * col1.z + s2.z * col2.x * col2.z;
    let syz = s2.x * col0.y * col0.z + s2.y * col1.y * col1.z + s2.z * col2.y * col2.z;

    // The projection Jacobian, to pixels: a magnification (f / z)^2 and the
    // perspective shear that tilts an off-axis gaussian's footprint.
    let focal = max(u.flags.z, 1e-6);
    let magn = focal / eye_depth;
    let shear = focal / (eye_depth * eye_depth);
    let tx = sxz * shear;
    let ty = syz * shear;
    let a = sxx * magn * magn + tx * tx;
    let b = sxy * magn * magn + tx * ty;
    let c = syy * magn * magn + ty * ty;

    // The min-blur floor (picasso's): a footprint narrower than a texel
    // aliases, so it is widened to one and its density scaled by the area
    // it gained.
    let half = (a + c) * 0.5;
    let lambdaMax = max(half + sqrt(max(((a - c) * 0.5) * ((a - c) * 0.5) + b * b, 0.0)), 1e-12);
    let widen = max(SPLAT_MIN_PX * SPLAT_MIN_PX / lambdaMax, 1.0);
    let aa = a * widen; let bb = b * widen; let cc = c * widen;
    let weight = 1.0 / widen;

    // The quad: a square around the footprint's extent. `reachPx` covers
    // the ellipse including its perspective tilt (the shear terms are
    // inside a, b, c), converted back to view units at this depth.
    let reachPx = SPLAT_DATA_CUTOFF * sqrt(max(aa, cc) + abs(bb));
    let reachView = reachPx * eye_depth / focal;
    let cornerView = centreView + vec3<f32>(corner * reachView, 0.0);

    // The quadratic form's inverse, pre-scaled into quad coordinates so the
    // fragment is three multiply-adds.
    let det = max(aa * cc - bb * bb, 1e-12);
    let invDet = 1.0 / det;
    let scale2 = reachPx * reachPx;

    out.clip = u.proj * vec4<f32>(cornerView, 1.0);
    out.colour = inst.colour;
    out.formA = cc * invDet * scale2;
    out.formB = -bb * invDet * scale2;
    out.formC = aa * invDet * scale2;
    out.gain = inst.scale.w;
    out.weight = weight;
    out.local = corner;
    out.viewPos = cornerView;
    return out;
}

//: The data cloud's fragment: the projected gaussian, faded at the rim.
@fragment
fn fs_smlm_field(in : SmlmOut) -> ChunkSplatTargets {
    if (in.gain <= 0.0) {
        discard;
    }
    let q2 = in.formA * in.local.x * in.local.x
           + 2.0 * in.formB * in.local.x * in.local.y
           + in.formC * in.local.y * in.local.y;
    let cut2 = SPLAT_DATA_CUTOFF * SPLAT_DATA_CUTOFF;
    if (q2 >= cut2) {
        discard;
    }
    if (clipped(in.viewPos)) {
        discard;
    }
    // The honest gaussian falloff, faded over the outer band so no rim
    // survives the cutoff.
    let fade = smoothstep(cut2, cut2 * SPLAT_DATA_FADE * SPLAT_DATA_FADE, q2);
    let density = exp(-0.5 * q2) * in.gain * in.weight * fade;
    if (density <= 1e-4) {
        discard;
    }
    var out : ChunkSplatTargets;
    out.field = vec4<f32>(in.colour.rgb * density, density);
    out.depth = vec4<f32>(0.0);
    out.normal = vec4<f32>(0.0);
    return out;
}

//: How deep the accumulation reaches behind the front surface, in sigmas along
//: the line of sight.
//:
//: **Why there is a depth test at all.** Additive accumulation has none, which
//: is right for a density field and wrong for a *surface*: the sum runs
//: straight through the model and picks up the far wall as well as the near,
//: so the density-weighted depth -- the height field the resolve
//: differentiates for its normals -- lands somewhere inside. On a sphere shell
//: that reconstructs a filled ball whose gradient points the wrong way:
//: measured, camera-lit, centre 132 and rim 175 where the sphere path gives
//: 198 and 135. The lighting was not merely dim, it was inside out.
//:
//: So: a prepass writes the front, and the accumulation takes only what lies
//: within a slab behind it. That is Zwicker's visibility splatting (EWA
//: Splatting, 2002), and the slab is what keeps it a *surface* rather than a
//: single layer of disjoint discs -- the splats around a pixel still compose,
//: which is the whole reason this path exists.
//:
//: Three sigmas, measured: on the mushroom demo a deeper slab pulls colour and
//: depth from behind the surface (a level's own tiles stop reading as tiles
//: and the proteins go pale), and a shallower one starves the grazing angles,
//: where a pixel's worth of surface spans many sigmas of depth -- at one sigma
//: the shell test covered 47% of its own silhouette.
const SPLAT_SLAB : f32 = 3.0;

//: How much of its own peak a splat must put in a pixel before it claims that
//: pixel's depth.
//:
//: A splat's quad reaches 2.5 sigma, where it paints essentially nothing. If
//: the prepass lets it claim depth out there, it stands in front of whatever is
//: behind at a range it never actually covers -- and the surface behind is
//: then rejected while the fringe itself resolves to less than the iso level.
//: That is a *hole*: black rings around every protein on the membrane, which is
//: what the first prepass drew. So a splat claims only its core.
//: How far out a splat claims the front, in sigmas.
//:
//: Not the full cutoff: out there a splat paints nothing, and a fringe that
//: claims the front stands in front of the surface behind it at a range it
//: never covers -- black rings around every protein on the membrane. Not the
//: old *density* threshold either, which cut a hard circle across a flat
//: stamp and drew those circles into every large atom.
const SPLAT_DEPTH_REACH : f32 = 1.0;

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex : u32,
           inst: ChunkSplatIn) -> ChunkSplatOut {
    return splat_atom(vertexIndex, inst);
}

@vertex
fn vs_gauss(@builtin(vertex_index) vertexIndex : u32,
            inst: ChunkGaussIn) -> ChunkSplatOut {
    return splat_gauss(vertexIndex, inst);
}

@vertex
fn vs_smlm_lod(@builtin(vertex_index) vertexIndex : u32,
               inst: ChunkGaussIn) -> ChunkSplatOut {
    // A parent level's data row: a real orientation, so the general
    // anisotropic path -- but data semantics (sigma as stored, the row's
    // own opacity, no stand-in stretch or gain).
    let centre = u.meshAnchor.xyz + placed(vec3<f32>(inst.dpos.xyz) * u.meshAnchor.w);
    let centreView = (u.view * vec4<f32>(centre, 1.0)).xyz;
    let sigma = u.chunkRange.x + inst.scale.xyz * u.chunkRange.y;
    let q = normalize(inst.rot);
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
        vec3<f32>(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
        vec3<f32>(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)),
    );
    var out = splat_out(splat_corner(vertexIndex), centreView, inst.colour,
                        sigma, splat_camera() * rotation, false);
    out.gain = inst.scale.w;
    return out;
}

@vertex
fn vs_depth(@builtin(vertex_index) vertexIndex : u32,
            inst: ChunkSplatIn) -> ChunkSplatOut {
    return splat_atom(vertexIndex, inst);
}

@vertex
fn vs_gauss_depth(@builtin(vertex_index) vertexIndex : u32,
                  inst: ChunkGaussIn) -> ChunkSplatOut {
    return splat_gauss(vertexIndex, inst);
}

//: Where this fragment's ray passes the Gaussian: `x` the squared distance of
//: closest approach in sigmas, `y` the view depth of the front of the
//: one-sigma ellipsoid along that ray.
//:
//: The ray is taken into the Gaussian's own frame, where it is the unit
//: sphere, exactly as `chunk_gauss.wgsl` intersects its ellipsoid. For a
//: sphere this reduces to the old `dot(local, local)` and the old
//: `depth - radius * sqrt(1 - r2)`; for anything else it is the difference
//: between drawing the shape and drawing its average.
fn splat_ray(in: ChunkSplatOut) -> vec2<f32> {
    let dir = normalize(in.viewPos);
    let u3 = vec3<f32>(dot(in.axisX, dir), dot(in.axisY, dir), dot(in.axisZ, dir));
    let v3 = vec3<f32>(dot(in.axisX, in.centreView), dot(in.axisY, in.centreView),
                       dot(in.axisZ, in.centreView));
    let uu = max(dot(u3, u3), 1e-12);
    let uv = dot(u3, v3);
    let vv = dot(v3, v3);
    let q2 = max(vv - uv * uv / uu, 0.0);
    // The near root where the ray meets one sigma; where it misses that
    // ellipsoid entirely, the point of closest approach is the honest answer.
    let disc = uv * uv - uu * (vv - 1.0);
    let t = select(uv / uu, (uv - sqrt(max(disc, 0.0))) / uu, disc > 0.0);
    return vec2<f32>(q2, -dir.z * t);
}

//: A splat whose front face is at or behind the eye is not drawn.
//:
//: Inside a cell the camera is inside beads, and their front faces are behind
//: it. There is no honest depth for those: reported negative they cancel the
//: splats around them, floored to zero they claim the near plane, and either
//: way the surface the resolve reconstructs sits on the camera. Measured from
//: inside the spine head, the whole screen came back with a surface 0.3 A
//: away, drawn from splats 6 A from the eye -- and the hi-z pyramid built from
//: that depth buffer then occluded the model, so the next frame's traversal
//: kept 26 chunks of 242 and the picture went black. The sphere path has
//: always dropped these (its ray-sphere root comes out negative and the
//: fragment discards); this is the same rule.

//: The sphere's answer to the same question, in a fifth of the arithmetic:
//: the quad coordinate *is* the distance, and the front of a sphere along a
//: ray is its centre less what the ray cuts off.
fn splat_ray_iso(in: ChunkSplatOut) -> vec2<f32> {
    let r2 = dot(in.local, in.local);
    let q2 = r2 * SPLAT_CUTOFF * SPLAT_CUTOFF;
    return vec2<f32>(q2, in.depthView - in.rayScale * sqrt(max(1.0 - r2, 0.0)));
}

//: The sphere's normal at this fragment: the quad coordinate is already the
//: offset from the centre in radii, so the third component is what is left.
fn splat_normal_iso(in: ChunkSplatOut) -> vec3<f32> {
    let r2 = min(dot(in.local, in.local), 1.0);
    return vec3<f32>(in.local.x, -in.local.y, sqrt(max(1.0 - r2, 1e-4)));
}

//: The ellipsoid's normal: the gradient of its quadratic form at the point
//: the ray comes closest, carried back out of the ellipsoid's own frame.
fn splat_normal_aniso(in: ChunkSplatOut) -> vec3<f32> {
    let dir = normalize(in.viewPos);
    let u3 = vec3<f32>(dot(in.axisX, dir), dot(in.axisY, dir), dot(in.axisZ, dir));
    let v3 = vec3<f32>(dot(in.axisX, in.centreView), dot(in.axisY, in.centreView),
                       dot(in.axisZ, in.centreView));
    let uu = max(dot(u3, u3), 1e-12);
    let uv = dot(u3, v3);
    let vv = dot(v3, v3);
    let disc = uv * uv - uu * (vv - 1.0);
    let t = select(uv / uu, (uv - sqrt(max(disc, 0.0))) / uu, disc > 0.0);
    let local = u3 * t - v3;
    let n = in.axisX * local.x + in.axisY * local.y + in.axisZ * local.z;
    // Toward the viewer, in the same frame the sphere's normal is written in:
    // the ellipsoid's outward gradient points away from the eye on the far
    // side, and a stand-in seen from outside is only ever seen from the near.
    let m = normalize(n);
    return vec3<f32>(m.x, -m.y, abs(m.z));
}

struct ChunkDepthOut {
    @location(0) field : vec4<f32>,
    @location(1) depth : vec4<f32>,
    @location(2) normal : vec4<f32>,
    @builtin(frag_depth) z : f32,
};

//: The prepass fragment: the front surface, one fragment at a time.
//:
//: **A dome, not a disc.** The quad is flat, so writing its depth stamps a
//: splat's whole footprint at one distance -- and where that stamp ends, the
//: surface behind takes over in a step. Inside a protein those steps are
//: circles, one per atom, and they are what the reconstruction then shades:
//: big atoms came out as rings with a hollow in the middle. Writing the
//: sphere's own front per fragment makes the union of overlapping splats
//: smooth, and leaves a step only at the silhouette, where there really is
//: one.
fn splat_depth(in: ChunkSplatOut, hit: vec2<f32>) -> ChunkDepthOut {
    if (hit.x > SPLAT_DEPTH_REACH * SPLAT_DEPTH_REACH || hit.y <= 0.0) {
        discard;
    }
    if (clipped(in.viewPos)) {
        discard;
    }
    // The point on this fragment's ray a slab behind the front face.
    let dir = normalize(in.viewPos);
    let depth = hit.y + in.rayScale * SPLAT_SLAB;
    let p = dir * (depth / max(-dir.z, 1e-6));
    let clip = u.proj * vec4<f32>(p, 1.0);

    var out : ChunkDepthOut;
    out.field = vec4<f32>(0.0);
    out.depth = vec4<f32>(0.0);
    out.normal = vec4<f32>(0.0);
    out.z = clamp(clip.z / max(clip.w, 1e-6), 0.0, 1.0);
    return out;
}

@fragment
fn fs_depth(in: ChunkSplatOut) -> ChunkDepthOut {
    return splat_depth(in, splat_ray_iso(in));
}

@fragment
fn fs_gauss_depth_frag(in: ChunkSplatOut) -> ChunkDepthOut {
    return splat_depth(in, splat_ray(in));
}

fn splat_field(in: ChunkSplatOut, hit: vec2<f32>, normal: vec3<f32>) -> ChunkSplatTargets {
    if (hit.x > SPLAT_CUTOFF * SPLAT_CUTOFF || hit.y <= 0.0) {
        discard;
    }
    // **The section planes cut splats too.** They were tested only on the
    // impostor path, so switching to splats quietly un-cut the model: a
    // section set in the panel did nothing, and the two representations
    // disagreed about what the scene was. The test is on the splat's own front
    // point, which is what the resolve shades.
    if (clipped(in.viewPos)) {
        discard;
    }
    let density = exp(-u.gauss.x * hit.x) * in.weight * in.gain
        // **The level's share of this region.** `u.chunkRange.z` is 1 when a
        // chunk owns its region outright and slides through the handover with
        // its parent. Under additive accumulation this is simply a weight on
        // the density -- the sum a resolve divides by carries it too, so a
        // half-faded parent and its half-faded children resolve to the same
        // surface the either of them alone would.
        * u.chunkRange.z;

    // **Colour by the square of the density, coverage by the density.** A
    // pixel's *coverage* is honestly the sum of what reaches it, and that is
    // what the iso level cuts on. Its *colour* is not: a membrane is a lattice
    // of beads of slightly different colours, and a linear mean of them beats
    // against the pixel grid -- a cross-hatch that lives in the colour field
    // alone (55% of its energy in the top of the spectrum, against the normal
    // field's 37%, which is clean). Squaring the weight lets the bead that
    // owns the pixel own its colour, the way an opaque sphere does.
    let sharp = density * density;
    var out : ChunkSplatTargets;
    out.field = vec4<f32>(in.colour.rgb * sharp, density);
    out.depth = vec4<f32>(hit.y * u.gauss.w * density, sharp, 0.0, 0.0);
    // **Weighted by the square of the density.** The colour of a pixel is
    // honestly the average of what covers it; its *normal* is not -- averaging
    // a splat's normal with its neighbour's pulls both toward the mean, and a
    // surface of them comes out with every atom's edge rounded off and the
    // shading compressed into the bright end (the Lambert map is crisp, the
    // picture is pale). Squaring the weight lets the splat that actually owns
    // the pixel win it.
    out.normal = vec4<f32>(normalize(normal) * sharp, sharp);
    return out;
}

@fragment
fn fs_main(in: ChunkSplatOut) -> ChunkSplatTargets {
    return splat_field(in, splat_ray_iso(in), splat_normal_iso(in));
}

@fragment
fn fs_gauss_field(in: ChunkSplatOut) -> ChunkSplatTargets {
    return splat_field(in, splat_ray(in), splat_normal_aniso(in));
}

//: The parent level's data fragment: the ray-ellipsoid distance as q^2, the
//: honest gaussian falloff, faded at the rim like the leaves (see
//: `fs_smlm_field`). The depth and normal targets stay at zero: nothing
//: shades a cloud as a surface.
@fragment
fn fs_smlm_field_lod(in: ChunkSplatOut) -> ChunkSplatTargets {
    let hit = splat_ray(in);
    let cut2 = SPLAT_DATA_CUTOFF * SPLAT_DATA_CUTOFF;
    if (hit.x >= cut2 || hit.y <= 0.0) {
        discard;
    }
    if (clipped(in.viewPos)) {
        discard;
    }
    let fade = smoothstep(cut2, cut2 * SPLAT_DATA_FADE * SPLAT_DATA_FADE, hit.x);
    let density = exp(-0.5 * hit.x) * in.weight * in.gain * fade;
    if (density <= 1e-4) {
        discard;
    }
    var out : ChunkSplatTargets;
    out.field = vec4<f32>(in.colour.rgb * density, density);
    out.depth = vec4<f32>(0.0);
    out.normal = vec4<f32>(0.0);
    return out;
}
