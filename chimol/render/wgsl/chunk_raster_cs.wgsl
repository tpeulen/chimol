// PRD-130 L3: the container's sub-pixel rows, rasterised in compute.
//
// Why not the rasteriser
// ----------------------
// A container row far from the camera is a pixel or less, and the hardware
// draws it as two triangles of a quad: vertex work for six corners, triangle
// setup for two, and a 2x2 block of fragment invocations for whatever is left
// of a pixel. Measured on the mushroom spine's far view, the leaves cost
// ~11 ns a row through the impostor (11M rows, 120 ms) and the ellipsoid
// stand-ins ~55 ns (1.3M rows, 70 ms) -- which is why the default detail had
// to be 12 px, and 12 px stand-ins are the lattice of pills. Nanite's answer
// (Karis 2021) is a software rasteriser for the triangles that are this small;
// here the primitives are spheres and discs a pixel or two across, and the
// same three passes do it:
//
//   1. `cs_raster_depth`: every row of a point group covers the pixels of its
//      footprint with `atomicMax` of a 32-bit depth key (nearest wins);
//   2. `cs_raster_ids`: the same footprints again; where the stored key is the
//      row's own, the row writes its id;
//   3. `chunk_raster.wgsl` (`fs_resolve`, in the scene pass): one fragment per
//      covered pixel shades the winning row with the shared `shade()` and
//      writes its depth, so it composes with everything else in the frame.
//
// 32-bit atomics only (WebGPU has no 64-bit ones). The key is the view depth
// of the row's front surface at the pixel, as float bits (positive floats
// order as integers), inverted so that the nearest is the largest and a
// cleared buffer (zero) is "nothing here".
//
// Storage buffers: atoms, gauss, records, ids, cargs, depth, hits, nearer = 8 of 8.

struct ChunkRecord {
    anchor : vec4<f32>,
    range  : vec4<f32>,
    rot0   : vec4<f32>,
    rot1   : vec4<f32>,
    rot2   : vec4<f32>,
    info   : vec4<u32>,   // first unit, rows, first global cluster, group | no-cull << 8
};

struct RasterParams {
    view     : mat4x4<f32>,
    proj     : mat4x4<f32>,
    viewport : vec4<f32>,   // the scene column in target pixels: x, y, w, h
    size     : vec4<u32>,   // target width, height, point-group mask, gauss mask
    shape    : vec4<f32>,   // x largest footprint radius (px), y disc reach (sigmas)
};

const CHUNK_GROUPS : u32 = 8u;
const UNIT_ROWS : u32 = 1024u;
const CLUSTER_ROWS : u32 = 64u;

@group(0) @binding(0) var<storage, read> atoms : array<u32>;
@group(0) @binding(1) var<storage, read> gauss : array<u32>;
@group(0) @binding(2) var<storage, read> records : array<ChunkRecord>;
@group(0) @binding(3) var<storage, read> ids : array<u32>;
@group(0) @binding(4) var<storage, read> cargs : array<u32>;
@group(0) @binding(5) var<storage, read_write> depth : array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> hits : array<vec2<u32>>;
@group(0) @binding(7) var<uniform> params : RasterParams;
// One word a workgroup (a cluster): whether pass 1 brought any pixel nearer.
// A cluster that did not has won none, and pass 2 leaves it out.
@group(0) @binding(8) var<storage, read_write> nearer : array<atomic<u32>>;

var<private> raised : bool = false;

fn lo16(w : u32) -> f32 { return f32(bitcast<i32>(w << 16u) >> 16u); }
fn hi16(w : u32) -> f32 { return f32(bitcast<i32>(w) >> 16u); }

struct Prim {
    ok      : bool,
    centre  : vec3<f32>,   // view space
    radius  : f32,         // view units
};

// Row `lane` of cluster `id`, in view space; `gaussian` names the pool.
fn prim(id : u32, lane : u32, gaussian : bool) -> Prim {
    var out : Prim;
    out.ok = false;
    let rec = records[id >> 10u];
    let row = (id & 1023u) * CLUSTER_ROWS + lane;
    if (row >= rec.info.y) {
        return out;
    }
    var d : vec3<f32>;
    var radius : f32;
    if (gaussian) {
        let w = (rec.info.x * UNIT_ROWS + row) * 6u;
        let w0 = gauss[w];
        let w1 = gauss[w + 1u];
        let w3 = gauss[w + 3u];
        let w4 = gauss[w + 4u];
        d = vec3<f32>(lo16(w0), hi16(w0), lo16(w1));
        let s = vec3<f32>(f32(w3 & 65535u), f32(w3 >> 16u), f32(w4 & 65535u)) / 65535.0;
        let sigma = rec.range.x + s * rec.range.y;
        // The disc's in-plane extent: the geometric mean of its two long axes
        // (the rows' axes are ascending), at the surfel reach.
        radius = params.shape.y * sqrt(max(sigma.y * sigma.z, 0.0));
    } else {
        let w = (rec.info.x * UNIT_ROWS + row) * 3u;
        let w0 = atoms[w];
        let w1 = atoms[w + 1u];
        d = vec3<f32>(lo16(w0), hi16(w0), lo16(w1));
        radius = rec.range.x + hi16(w1) * (1.0 / 32767.0) * rec.range.y;
    }
    let local = d * rec.anchor.w;
    let placed = rec.anchor.xyz + vec3<f32>(dot(rec.rot0.xyz, local), dot(rec.rot1.xyz, local),
                                            dot(rec.rot2.xyz, local));
    out.centre = (params.view * vec4<f32>(placed, 1.0)).xyz;
    out.radius = radius;
    out.ok = true;
    return out;
}

// Rasterise one row: its footprint's keys (pass 1) or, where it won, its id
// (pass 2).
fn raster_row(id : u32, lane : u32, gaussian : bool, write_ids : bool) {
    let p = prim(id, lane, gaussian);
    if (!p.ok) {
        return;
    }
    let eye = -p.centre.z;
    if (eye <= p.radius) {
        return;                         // at or behind the eye: not this path's
    }
    let clip = params.proj * vec4<f32>(p.centre, 1.0);
    if (clip.w <= 0.0) {
        return;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.z < 0.0 || ndc.z > 1.0) {
        return;                         // beyond the near or far plane
    }
    let vp = params.viewport;
    let px = vp.x + (ndc.x * 0.5 + 0.5) * vp.z;
    let py = vp.y + (0.5 - ndc.y * 0.5) * vp.w;
    // Pixels per view unit at this depth (the projection's y scale over w).
    let ppu = params.proj[1][1] * 0.5 * vp.w / clip.w;
    let rp = min(p.radius * ppu, params.shape.x);
    if (px + rp < vp.x || py + rp < vp.y || px - rp >= vp.x + vp.z || py - rp >= vp.y + vp.w) {
        return;
    }
    // **Coverage, not presence.** A row under a pixel would otherwise claim
    // its whole pixel, and the sparse things standing proud of a surface --
    // the proteins on a membrane -- would win pixel after pixel they only
    // touch: measured, the far view's specks came out at several times the
    // area the 2x reference gives them. So a footprint smaller than its pixel
    // claims it with probability equal to the area it covers, by a hash of
    // the row (the same in both passes, so the passes agree).
    let area = 3.14159265 * rp * rp;
    if (area < 1.0) {
        var hsh = id * 747796405u + lane * 2891336453u + 1u;
        hsh = ((hsh >> ((hsh >> 28u) + 4u)) ^ hsh) * 277803737u;
        hsh = (hsh >> 22u) ^ hsh;
        if (f32(hsh & 0xFFFFu) * (1.0 / 65536.0) >= area) {
            return;
        }
    }
    let reach = max(rp, 0.5);
    let x0 = i32(floor(px - reach + 0.5));
    let x1 = i32(floor(px + reach - 0.5));
    let y0 = i32(floor(py - reach + 0.5));
    let y1 = i32(floor(py + reach - 0.5));
    let w = i32(params.size.x);
    let h = i32(params.size.y);
    let lo = vec2<i32>(i32(vp.x), i32(vp.y));
    let hi = vec2<i32>(min(i32(vp.x + vp.z), w), min(i32(vp.y + vp.w), h));
    let tag = vec2<u32>(id, lane | select(0u, 256u, gaussian));
    for (var y = max(y0, lo.y); y <= min(y1, hi.y - 1); y = y + 1) {
        for (var x = max(x0, lo.x); x <= min(x1, hi.x - 1); x = x + 1) {
            let dx = (f32(x) + 0.5 - px) / max(rp, 1e-6);
            let dy = (f32(y) + 0.5 - py) / max(rp, 1e-6);
            let q = dx * dx + dy * dy;
            // A footprint under a pixel still claims the pixel it is in.
            if (q > 1.0 && !(x == i32(floor(px)) && y == i32(floor(py)))) {
                continue;
            }
            let front = max(eye - p.radius * sqrt(max(1.0 - q, 0.0)), 1e-6);
            let key = ~bitcast<u32>(front);
            let at = u32(y * w + x);
            if (write_ids) {
                if (atomicLoad(&depth[at]) == key) {
                    hits[at] = tag;
                }
            } else {
                // Read first: most rows are behind what is there, and a read is cheaper.
                if (atomicLoad(&depth[at]) <= key && atomicMax(&depth[at], key) <= key) {
                    raised = true;
                }
            }
        }
    }
}

// Thread `t` of the dispatch -> (group, row) over the point groups' rows, in
// group order; each group's instance count and first id are what the cut
// (`gpu_cull.wgsl` `cs_chunk_cut`) wrote for it this frame.
fn raster(t : u32, write_ids : bool) {
    var rest = t;
    for (var g = 0u; g < CHUNK_GROUPS; g = g + 1u) {
        if (((params.size.z >> g) & 1u) == 0u) {
            continue;
        }
        let count = cargs[g * 4u + 1u];
        if (rest < count) {
            let base = cargs[CHUNK_GROUPS * 4u + g];
            let id = ids[base + rest / CLUSTER_ROWS];
            raster_row(id, rest % CLUSTER_ROWS, ((params.size.w >> g) & 1u) == 1u, write_ids);
            return;
        }
        rest = rest - count;
    }
}

@compute @workgroup_size(64)
fn cs_raster_depth(@builtin(workgroup_id) wid : vec3<u32>,
                   @builtin(local_invocation_index) lid : u32) {
    let group = wid.x + wid.y * 65535u;
    raster(group * 64u + lid, false);
    if (raised) {
        atomicStore(&nearer[group], 1u);
    }
}

@compute @workgroup_size(64)
fn cs_raster_ids(@builtin(workgroup_id) wid : vec3<u32>,
                 @builtin(local_invocation_index) lid : u32) {
    let group = wid.x + wid.y * 65535u;
    if (atomicLoad(&nearer[group]) != 0u) {
        raster(group * 64u + lid, true);
    }
}
