// Turn the accumulated Gaussian field into a lit surface, one fullscreen pass.
//
// `gauss_splat.wgsl` leaves an offscreen RGBA target holding the
// density-weighted colour sum in `rgb` and the density in `a`. This reads it,
// cuts at the iso level, and shades what is left.
//
// The normal is the field's own gradient
// --------------------------------------
// A meshed surface carries a normal per vertex, computed from the analytic
// density gradient. Here there are no vertices, so the normal comes from the
// *screen-space* gradient of the accumulated density -- central differences on
// the four neighbouring texels, with `z` fixed at one and the whole thing
// normalised. That is exact for a height field and an approximation for a
// surface in perspective, and the approximation is invisible at the scale a
// molecular surface is looked at: what it gets wrong is the shading of a
// silhouette seen edge-on, where the true normal is perpendicular to the view
// and this one leans toward the camera.
//
// It also has one real virtue over a mesh normal: it costs four texture reads
// and no geometry, so the surface stays smooth however far the camera zooms in.
// A mesh at a 0.5 A grid spacing shows its facets by then.
//
// The shading goes through the shared `shade()`
// ---------------------------------------------
// Not a private Blinn-Phong. chimol's light rig is a *setting* -- key, fill,
// ambient, specular, rim, and a depth cue measured over the scene -- and a
// surface lit by its own hardcoded rig is a surface that stops matching the
// cartoon beside it the moment anyone changes the lighting. That mismatch is
// exactly the bug this codebase already paid for once, when the WebGPU backend
// carried a `DEFAULT_LIGHTING` dict that matched none of the configured values.

@group(1) @binding(0) var densityTexture : texture_2d<f32>;
@group(1) @binding(1) var densitySampler : sampler;
//: The density-weighted view depth, accumulated alongside the field. Dividing
//: it by the density gives the depth of the surface at this pixel, and *that*
//: is the height field whose gradient is a normal worth shading.
@group(1) @binding(2) var depthTexture : texture_2d<f32>;
//: The density-weighted **normal**, accumulated with the field. Each splat
//: wrote its own, analytically; this is their average -- smooth where splats
//: overlap and crisp where one ends. It replaces the screen-space gradient of
//: the depth, and with it the weave, the rings, and the blur that hiding
//: either one cost.
@group(1) @binding(3) var normalTexture : texture_2d<f32>;
//: The SMLM field's own maximum (see `gauss_max.wgsl`), bound at group 2 by
//: the data resolve: the saturation scale is a *fraction of the brightest
//: texel*, so the picture keeps its dynamic range whatever the zoom.

struct ResolveOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) uv         : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex : u32) -> ResolveOut {
    // One triangle covering the screen, derived from the index: no vertex
    // buffer, no index buffer, and no seam down the diagonal of a two-triangle
    // quad.
    let uv = vec2<f32>(
        f32((vertexIndex << 1u) & 2u),
        f32(vertexIndex & 2u),
    );
    var out : ResolveOut;
    out.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    // WebGPU's texture origin is the top left and clip space's is the bottom
    // left, so the sampling coordinate is flipped in y. Getting this wrong
    // renders the surface upside down over a molecule that is the right way up.
    out.uv = vec2<f32>(uv.x, 1.0 - uv.y);
    return out;
}

//: Depth of the surface at a sampling point: the weighted mean of the front
//: faces that reach it, or zero where nothing does. The caller samples both
//: textures before any data-dependent discard: WGSL requires implicit-LOD
//: texture samples to execute in uniform control flow.
fn surfaceDepth(density: f32, weighted: vec4<f32>) -> f32 {
    if (density < 1e-4) {
        return 0.0;
    }
    // Un-normalised: the splat scaled the depth by `u.gauss.w` to fit a
    // blendable 16-bit target.
    return weighted.r / (density * max(u.gauss.w, 1e-9));
}

//: The surface normal here: the average of the normals the splats reaching
//: this texel wrote, in view space.
fn surfaceNormal(acc: vec4<f32>) -> vec3<f32> {
    if (acc.a < 1e-4 || dot(acc.xyz, acc.xyz) < 1e-12) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return normalize(acc.xyz / acc.a);
}

//: How wide the height field is smoothed before it is differentiated, in
//: texels, and how far apart two samples may be in depth and still belong to
//: the same surface.
//:
//: A splat two pixels across leaves a bump two pixels across, and a gradient
//: taken across one texel turns a lattice of those into a corrugated iron
//: roof -- which is the cross-hatch the membrane shows, and it is in the
//: *normal*, not the density (the density field is smooth; the normal map is
//: a herringbone). Low-passing the height field at the scale of the splats
//: leaves the shape of the protein and drops the weave.
//: Where the iso edge starts to fade in, as a fraction of the iso level.
const ISO_FEATHER : f32 = 0.5;

struct ResolveFragmentOutput {
    @location(0) colour : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_main(in: ResolveOut) -> ResolveFragmentOutput {
    let field = textureSample(densityTexture, densitySampler, in.uv);
    let weighted_depth = textureSample(depthTexture, densitySampler, in.uv);
    let weighted_normal = textureSample(normalTexture, densitySampler, in.uv);
    let density = field.a;
    let iso = u.gauss.y;
    // **The iso level as an edge, not a stencil.** Cutting hard at one number
    // gives every blob a jagged border of fully-lit pixels against nothing,
    // which is what makes a field of splats read as a sheet of cut-out
    // spheres. The last half of the way to the iso level is spent as coverage
    // instead, so the boundary fades over a pixel or two the way the density
    // it stands for actually falls.
    let coverage = smoothstep(iso * ISO_FEATHER, iso, density);
    if (coverage <= 0.0) {
        discard;
    }

    let texel = vec2<f32>(1.0) / vec2<f32>(textureDimensions(densityTexture));
    let centre = surfaceDepth(density, weighted_depth);
    // **The splats' own normal, averaged.** Not the gradient of the depth
    // field: that gradient was the source of every complaint this path drew --
    // a weave on the membrane (the ripple *between* splats), rings inside
    // large atoms (the step where a splat stopped claiming the front), and a
    // flat, blurred picture with no depth left to read once either was
    // smoothed away. A splat knows its own normal exactly.
    let normal = surfaceNormal(weighted_normal);

    var s : Surface;
    // The weighted mean colour: the splat pass accumulated colour premultiplied
    // by density, so this is the average of the atoms that reach this pixel.
    // Divided by the *squared* weight it was accumulated with; see
    // `chunk_splat.wgsl`. `density` stays the coverage the iso level cuts on.
    let sharp = weighted_depth.g;
    s.colour = vec4<f32>(field.rgb / max(sharp, 1e-6), u.gauss.z);
    s.normal = normal;
    let ndc_x = in.uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - in.uv.y * 2.0;
    let view_x = ndc_x * centre / max(u.proj[0][0], 1e-6);
    let view_y = ndc_y * centre / max(u.proj[1][1], 1e-6);
    let view_pos = vec3<f32>(view_x, view_y, -centre);
    // The section test, on the reconstructed surface.
    if (clipped(view_pos)) {
        discard;
    }

    s.viewPos = view_pos;

    // **No screen-space crevice term.** It differentiates the depth field,
    // and that field is a density-weighted sum in a 16-bit float: a flat
    // surface comes back with a step of about a pixel's worth of depth in it,
    // and differentiating *that* draws a fine cross-hatch over the whole
    // model -- measured, 68% of the crop's energy in the top of the spectrum
    // against 31% without it and 56% for the sphere path's honest bead
    // lattice. Gating it below the quantisation did not help: the noise is
    // the size of the crevices it was looking for. The shape comes from the
    // splats' own normals, which need no differencing at all.
    //
    // `occlusion` is the impostor path's convention -- what the builder has
    // already multiplied into the colour, used only to damp ambient, rim and
    // environment. Every sphere passes 1.0; so does this.
    s.occlusion = 1.0;

    var out : ResolveFragmentOutput;
    var lit = shade(s, true);
    if (u.gauss.z < 0.35) {
        lit = vec4<f32>(vec3<f32>(density * 0.2), 1.0);
    } else if (u.gauss.z < 0.65) {
        lit = vec4<f32>(normal * 0.5 + 0.5, 1.0);
    } else if (u.gauss.z < 0.9) {
        lit = vec4<f32>(s.colour.rgb, 1.0);
    }
    out.colour = vec4<f32>(lit.rgb, lit.a * coverage);
    let clip_p = u.proj * vec4<f32>(view_pos, 1.0);
    out.depth = clamp(clip_p.z / max(clip_p.w, 1e-6), 0.0, 1.0);
    return out;
}

//: The SMLM resolve: a **density picture**, not a surface.
//:
//: A localization cloud accumulates density and density-weighted colour, and
//: the picture that shows it is picasso's: brightness `1 - exp(-contrast *
//: density / scale)` through a warm ramp -- dim for one emitter, saturated
//! where hundreds overlap. `u.gauss` is read as (unused falloff -- the field
//! carries its own, saturation scale, overall opacity, contrast); contrast
//! rides the fourth slot, which only the surface resolve ever used for depth
//! normalisation.
//:
//: **The colour is not pre-multiplied.** The pass blends with
//: `src_alpha / one_minus_src_alpha`, so the frame receives `colour * alpha`;
//! multiplying the brightness into the colour as well made every lit pixel
//! `b^2` -- measured on the shipped cloud, p50 == p90 == p99 at 161: one flat
//! sheet with no dynamic range at all, which is what "looks wrong" was.
struct SmlmOut {
    @location(0) colour : vec4<f32>,
};

@group(2) @binding(0) var maxTexture : texture_2d<f32>;

@fragment
fn fs_smlm(in : ResolveOut) -> SmlmOut {
    let field = textureSample(densityTexture, densitySampler, in.uv);
    let top = max(textureSample(maxTexture, densitySampler, vec2<f32>(0.5)).r, 1e-3);
    let density = field.a;
    if (density < 1e-4) {
        discard;
    }
    // The saturation scale: the field's own brightest texel, times the
    // panel's exposure fraction. `u.gauss.w` is the gamma of the response.
    //
    // **Gamma, not `1 - exp`.** An exponential against the field's own peak
    // saturated everything within two sigma of it: for a lone emitter the
    // peak *is* the scale, so the splat rendered as a flat disc with a
    // cliff -- measured, a plateau at 1.0 from the centre out past one
    // sigma, then 1.00 0.98 0.92 0.18 0.00 in four pixels. A power curve
    // keeps the dome (a lone localization reads as a soft blob, the way it
    // does in every localization image) and still saturates a dense core.
    let gamma = max(u.gauss.w, 0.2);
    let scale = max(top * u.gauss.y, 1e-4);
    let brightness = pow(clamp(density / scale, 0.0, 1.0), 1.0 / gamma);
    // The emitter's own colour, dimmed at the low end and pushed toward
    // white at the top: the ramp keeps the hue (multi-channel data stays
    // separable) and gives the eye the density axis back.
    let base = field.rgb / max(density, 1e-6);
    let dim = base * 0.22;
    let hot = normalize(base + vec3<f32>(0.45)) * 1.25;
    let ramp = select(mix(dim, base, smoothstep(0.0, 0.45, brightness)),
                      mix(base, hot, smoothstep(0.55, 1.0, brightness)),
                      brightness > 0.5);
    var out : SmlmOut;
    out.colour = vec4<f32>(ramp, brightness * u.gauss.z);
    return out;
}
