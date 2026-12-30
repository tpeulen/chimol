// PRD-130 L3, pass 3: the compute-rasterised container rows, shaded.
//
// `chunk_raster_cs.wgsl` left, per pixel, the nearest row's depth key and its
// id. One full-screen triangle in the scene pass reads them back: a pixel no
// row claimed is discarded, any other is shaded from the row it names with
// the shared `shade()` -- the sphere hit under the pixel's ray for an atom,
// the stored normal for a surfel -- and writes that surface's depth, so the
// rest of the frame composes with it through the depth test as with any
// opaque draw.
//
// Prefixed with `shading.wgsl` for the uniform block, `ChunkEntry`,
// `sphere_surface()` and `shade()`.

struct RasterFrame {
    viewport : vec4<f32>,   // the scene column: x, y, w, h
    size     : vec4<f32>,   // target width, height; z disc reach (sigmas); w bend
};

@group(1) @binding(0) var<storage, read> ratoms : array<u32>;
@group(1) @binding(1) var<storage, read> rgauss : array<u32>;
@group(1) @binding(2) var<storage, read> rrecords : array<ChunkEntry>;
@group(1) @binding(3) var<storage, read> rdepth : array<u32>;
@group(1) @binding(4) var<storage, read> rhits : array<vec2<u32>>;
@group(1) @binding(5) var<uniform> rframe : RasterFrame;

struct RasterOut {
    @location(0) colour : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@vertex
fn vs_resolve(@builtin(vertex_index) i : u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos : vec4<f32>) -> RasterOut {
    let width = u32(rframe.size.x);
    let at = u32(pos.y) * width + u32(pos.x);
    if (rdepth[at] == 0u) {
        discard;
    }
    let hit = rhits[at];
    let id = hit.x;
    let lane = hit.y & 255u;
    let gaussian = (hit.y & 256u) != 0u;
    let e = rrecords[id >> 10u];
    let row = (id & 1023u) * POOL_CLUSTER_ROWS + lane;

    var dpos : vec3<f32>;
    var colour : vec4<f32>;
    var radius : f32;
    var normal_axis = vec3<f32>(0.0);
    var flat_disc = false;
    if (gaussian) {
        let w = (e.info.x * POOL_UNIT_ROWS + row) * 6u;
        let w0 = rgauss[w];
        let w1 = rgauss[w + 1u];
        let w3 = rgauss[w + 3u];
        let w4 = rgauss[w + 4u];
        let w5 = rgauss[w + 5u];
        dpos = vec3<f32>(f32(lo_i16(w0)), f32(hi_i16(w0)), f32(lo_i16(w1)));
        colour = unorm8x4_of(rgauss[w + 2u]);
        let s = vec3<f32>(f32(w3 & 65535u), f32(w3 >> 16u), f32(w4 & 65535u)) / 65535.0;
        let sigma = e.range.x + s * e.range.y;
        radius = rframe.size.z * sqrt(max(sigma.y * sigma.z, 0.0));
        // The thin axis is the rotation's first column (`chm._fit_cells`).
        let qv = vec4<f32>(f32(bitcast<i32>(w5 << 24u) >> 24u), f32(bitcast<i32>(w5 << 16u) >> 24u),
                           f32(bitcast<i32>(w5 << 8u) >> 24u), f32(bitcast<i32>(w5) >> 24u)) / 127.0;
        let q = normalize(qv);
        let axis0 = vec3<f32>(1.0 - 2.0 * (q.y * q.y + q.z * q.z), 2.0 * (q.x * q.y + q.z * q.w),
                              2.0 * (q.x * q.z - q.y * q.w));
        let placed = placed_by(e.rot0.xyz, e.rot1.xyz, e.rot2.xyz, axis0);
        normal_axis = normalize((u.view * vec4<f32>(placed, 0.0)).xyz);
        flat_disc = sigma.x < 0.5 * sigma.z;
    } else {
        let w = (e.info.x * POOL_UNIT_ROWS + row) * 3u;
        let w0 = ratoms[w];
        let w1 = ratoms[w + 1u];
        dpos = vec3<f32>(f32(lo_i16(w0)), f32(hi_i16(w0)), f32(lo_i16(w1)));
        colour = unorm8x4_of(ratoms[w + 2u]);
        radius = e.range.x + f32(hi_i16(w1)) * (1.0 / 32767.0) * e.range.y;
    }
    let centre = e.anchor.xyz + placed_by(e.rot0.xyz, e.rot1.xyz, e.rot2.xyz, dpos * e.anchor.w);
    let centreView = (u.view * vec4<f32>(centre, 1.0)).xyz;

    // The pixel's ray at the depth of the row's centre, from the projection's
    // own rows (see `impostor.wgsl` `fs_resolve`: jitter and orthographic
    // cameras are both exact this way).
    let vp = rframe.viewport;
    let ndc = vec2<f32>((pos.x - vp.x) / vp.z * 2.0 - 1.0,
                        1.0 - (pos.y - vp.y) / vp.w * 2.0);
    let z = centreView.z;
    let P = u.proj;
    let wc = P[2][3] * z + P[3][3];
    let corner = vec3<f32>((ndc.x * wc - P[2][0] * z - P[3][0]) / P[0][0],
                           (ndc.y * wc - P[2][1] * z - P[3][1]) / P[1][1],
                           z);

    var s : Surface;
    s.colour = vec4<f32>(colour.rgb, 1.0);
    s.occlusion = 1.0;
    if (flat_disc) {
        var n = normal_axis;
        if (dot(n, centreView) > 0.0) {
            n = -n;
        }
        s.normal = normalize(n + rframe.size.w * normalize(-centreView));
        s.viewPos = corner;
    } else {
        // Shaded as the sphere **filling the pixel it won**: a row under a
        // pixel is a sample of what that pixel averages over, and a sphere a
        // quarter of a pixel wide hit only at its exact centre would shade
        // every other pixel from its rim -- a dark, noisy membrane. Inflated
        // to the pixel, its normal walks the sphere with the row's sub-pixel
        // offset, and the average is the sphere's average.
        let pix = abs(wc) / max(P[1][1] * 0.5 * vp.w, 1e-12);
        let radius = max(radius, 0.75 * pix);
        let h = sphere_surface(corner, centreView, radius);
        if (h.ok) {
            s.normal = h.normal;
            s.viewPos = h.hit;
        } else {
            // A footprint under a pixel claims the pixel it is in, whose
            // centre may miss the sphere: take the rim point nearest the ray.
            var off = (corner - centreView).xy;
            let len = length(off);
            if (len > 0.999 * radius) {
                off = off * (0.999 * radius / max(len, 1e-12));
            }
            let up = sqrt(max(radius * radius - dot(off, off), 0.0));
            s.normal = normalize(vec3<f32>(off, up));
            s.viewPos = centreView + vec3<f32>(off, up);
        }
    }
    if (clipped(s.viewPos)) {
        discard;
    }
    var out : RasterOut;
    out.colour = shade(s, true);
    let clip = u.proj * vec4<f32>(s.viewPos, 1.0);
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return out;
}
