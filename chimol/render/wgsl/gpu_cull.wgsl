// GPU-driven cluster culling with a two-phase hierarchical depth.
//
// The scheme (Aaltonen & Haar, SIGGRAPH 2015; Wihlidal, GDC 2016; cellVIEW,
// Le Muzic et al. 2015): atoms are already ordered into Morton runs of at most
// 256 (`render/cluster.py`), each with a bounding sphere. Per frame:
//
//   phase 1  every cluster: frustum test (this frame's camera), then an
//            occlusion test against LAST frame's depth pyramid with LAST
//            frame's camera. Visible -> its rows are copied into the draw
//            buffer and its atom count added to the indirect draw's
//            instance count. Occluded -> its id goes on a "deferred" list.
//   draw     one drawIndirect of the compacted rows (the scene pass).
//   pyramid  the depth this frame has so far, reduced to a max-depth mip
//            chain (the farthest surface per texel).
//   phase 2  every deferred cluster, re-tested against THIS frame's pyramid
//            with this frame's camera. Visible -> second compacted buffer,
//            second drawIndirect. This catches every cluster the stale
//            prediction hid wrongly, so nothing pops.
//
// The rows are copied as u32 words, whatever the vertex layout, so the
// impostor shader draws the compacted buffer unchanged. No CPU readback
// anywhere: the instance count lives in the indirect buffer the GPU wrote.
// `firstInstance` is always 0 (the copy puts rows at the front), so the
// optional `indirect-first-instance` feature is never needed.
//
// Storage buffers per stage: clusters, src, dst, args, deferred, pyramid = 6
// of the baseline 8; the instanced kernels swap `src` for `perm` and
// `placements`, 7.
//
// Depth convention: `params.mode.z` is 1 for Reversed-Z (larger = nearer,
// cleared to 0) and 0 for conventional (cleared to 1). "Farthest" is the min
// in the first and the max in the second; a cleared texel is then the
// farthest value possible and occludes nothing -- the safe direction.

struct Cluster {
    sphere : vec4<f32>,        // xyz centre (draw space), w radius
    range  : vec4<u32>,        // x first row, y row count
};

struct Params {
    vp        : mat4x4<f32>,   // the camera the pyramid was rendered with
    planes    : array<vec4<f32>, 6>,   // this frame's frustum, inside if n.c + d >= -r
    viewport  : vec4<f32>,     // the pyramid camera's viewport, target pixels
    surface   : vec4<f32>,     // target width, height (pixels)
    pyr       : vec4<u32>,     // level-0 width, height, level count, valid
    mode      : vec4<u32>,     // clusters, words per row, reversed-Z, phase (1|2)
    inst      : vec4<u32>,     // instanced: copies, atoms per copy
    // PRD-129 N1, the Nanite cut. lodp: this frame's eye in draw space, tau
    // (pixels). lodq: pixels per unit at distance 1 (or everywhere when
    // orthographic), orthographic flag, near clamp, enabled flag.
    lodp      : vec4<f32>,
    lodq      : vec4<f32>,
};

// One cluster of the hierarchy (`render/nanite/atoms.py`): its LOD sphere,
// its parent's LOD sphere, its error and its parent's error (object units;
// the root's parent error is ~3e38). Leaves have error 0.
struct LodNode {
    own    : vec4<f32>,
    parent : vec4<f32>,
    err    : vec4<f32>,        // x own error, y parent error
};

// One placement of an instanced prototype (`impostor_instanced.wgsl`'s
// `Instance`, the same 96-byte record).
struct Instance {
    m      : mat4x4<f32>,
    colour : vec4<f32>,
    phase  : f32,
    pad0   : f32,
    pad1   : f32,
    pad2   : f32,
};

struct DrawArgs {
    vertex_count   : u32,
    instance_count : atomic<u32>,
    first_vertex   : u32,
    first_instance : u32,
};

struct Deferred {
    count : atomic<u32>,
    pad0  : u32,
    pad1  : u32,
    pad2  : u32,
    ids   : array<u32>,
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> clusters : array<Cluster>;
@group(0) @binding(2) var<storage, read> src : array<u32>;
@group(0) @binding(3) var<storage, read_write> dst : array<u32>;
@group(0) @binding(4) var<storage, read_write> args : DrawArgs;
@group(0) @binding(5) var<storage, read_write> deferred : Deferred;
@group(0) @binding(6) var<storage, read> pyramid : array<f32>;
// Instanced only: the pack-time Morton permutation (row -> atom) and the
// placements. A culled instanced draw writes `copy * M + atom` ids to `dst`.
@group(0) @binding(7) var<storage, read> perm : array<u32>;
@group(0) @binding(8) var<storage, read> placements : array<Instance>;
// PRD-129 N1: the hierarchy's LOD records, one per cluster (phase 1 only).
// Storage buffers: plain phase 1 = 7, instanced phase 1 = 8 of 8.
@group(0) @binding(13) var<storage, read> lod : array<LodNode>;

var<workgroup> wg_draw  : u32;
var<workgroup> wg_base  : u32;
var<workgroup> wg_first : u32;
var<workgroup> wg_count : u32;
var<workgroup> wg_copy  : u32;

fn level_dims(level : u32) -> vec2<u32> {
    var d = params.pyr.xy;
    for (var i = 0u; i < level; i = i + 1u) {
        d = (d + vec2<u32>(1u)) / 2u;
    }
    return max(d, vec2<u32>(1u));
}

fn level_offset(level : u32) -> u32 {
    var d = params.pyr.xy;
    var off = 0u;
    for (var i = 0u; i < level; i = i + 1u) {
        off = off + d.x * d.y;
        d = max((d + vec2<u32>(1u)) / 2u, vec2<u32>(1u));
    }
    return off;
}

fn farther(a : f32, b : f32) -> f32 {
    if (params.mode.z == 1u) { return min(a, b); }
    return max(a, b);
}

fn in_frustum(c : vec3<f32>, r : f32) -> bool {
    for (var i = 0u; i < 6u; i = i + 1u) {
        let p = params.planes[i];
        if (dot(p.xyz, c) + p.w < -r) {
            return false;
        }
    }
    return true;
}

// Is the sphere certainly behind what the pyramid holds?
fn occluded(c : vec3<f32>, r : f32) -> bool {
    if (params.pyr.w == 0u) {
        return false;
    }
    var lo = vec2<f32>(1e30);
    var hi = vec2<f32>(-1e30);
    var nearest = -1e30;
    if (params.mode.z == 0u) { nearest = 1e30; }
    for (var k = 0u; k < 8u; k = k + 1u) {
        let s = vec3<f32>(
            select(-r, r, (k & 1u) != 0u),
            select(-r, r, (k & 2u) != 0u),
            select(-r, r, (k & 4u) != 0u));
        let clip = params.vp * vec4<f32>(c + s, 1.0);
        if (clip.w <= 1e-4) {
            // The box reaches the eye plane: no rectangle, so no claim.
            return false;
        }
        let ndc = clip.xyz / clip.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        if (params.mode.z == 1u) { nearest = max(nearest, ndc.z); }
        else { nearest = min(nearest, ndc.z); }
    }
    let vp = params.viewport;
    var x0 = vp.x + (lo.x * 0.5 + 0.5) * vp.z;
    var x1 = vp.x + (hi.x * 0.5 + 0.5) * vp.z;
    var y0 = vp.y + (0.5 - hi.y * 0.5) * vp.w;
    var y1 = vp.y + (0.5 - lo.y * 0.5) * vp.w;
    if (x1 < 0.0 || y1 < 0.0 || x0 >= params.surface.x || y0 >= params.surface.y) {
        return false;
    }
    x0 = clamp(x0, 0.0, params.surface.x - 1.0);
    x1 = clamp(x1, 0.0, params.surface.x - 1.0);
    y0 = clamp(y0, 0.0, params.surface.y - 1.0);
    y1 = clamp(y1, 0.0, params.surface.y - 1.0);
    let size = max(max(x1 - x0, y1 - y0), 1.0);
    // Texels of level L span 2^(L+1) pixels; pick L so the rectangle covers
    // at most two texels per axis.
    var level = u32(max(ceil(log2(size)) - 2.0, 0.0));
    level = min(level, params.pyr.z - 1u);
    let span = f32(1u << (level + 1u));
    let dims = level_dims(level);
    let t0 = min(vec2<u32>(vec2<f32>(x0, y0) / span), dims - vec2<u32>(1u));
    let t1 = min(vec2<u32>(vec2<f32>(x1, y1) / span), dims - vec2<u32>(1u));
    let base = level_offset(level);
    var far = pyramid[base + t0.y * dims.x + t0.x];
    for (var ty = t0.y; ty <= t1.y; ty = ty + 1u) {
        for (var tx = t0.x; tx <= t1.x; tx = tx + 1u) {
            far = farther(far, pyramid[base + ty * dims.x + tx]);
        }
    }
    let eps = 1e-6;
    if (params.mode.z == 1u) {
        return nearest < far - eps;
    }
    return nearest > far + eps;
}

// Pixels an error of `err` subtends at the nearest point of `sphere`
// (`render/nanite/lod.py::projected_error`, the CPU reference).
fn lod_pixels(sphere : vec4<f32>, err : f32) -> f32 {
    if (err <= 0.0) { return 0.0; }
    if (err >= 1e37) { return 3.0e38; }
    if (params.lodq.y > 0.5) { return err * params.lodq.x; }
    let d = length(sphere.xyz - params.lodp.xyz) - sphere.w;
    if (d <= params.lodq.z) { return 3.0e38; }
    return err * params.lodq.x / d;
}

// The cut (Karis 2021): drawn iff projected_error(self) <= tau <
// projected_error(parent). Each cluster decides alone; the errors and LOD
// spheres are monotone up the tree, so exactly one cluster on every
// root-to-leaf path passes. `m` and `scale` place an instanced copy.
fn lod_cut(ci : u32, m : mat4x4<f32>, scale : f32) -> bool {
    if (params.lodq.w < 0.5) { return true; }
    let node = lod[ci];
    let own = vec4<f32>((m * vec4<f32>(node.own.xyz, 1.0)).xyz, node.own.w * scale);
    let par = vec4<f32>((m * vec4<f32>(node.parent.xyz, 1.0)).xyz, node.parent.w * scale);
    let tau = params.lodp.w;
    return lod_pixels(own, node.err.x * scale) <= tau
        && lod_pixels(par, node.err.y * scale) > tau;
}

const IDENTITY = mat4x4<f32>(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0),
                             vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));

fn copy_rows(lid : u32) {
    let words = params.mode.y;
    let total = wg_count * words;
    let from_ = wg_first * words;
    let to_ = wg_base * words;
    for (var i = lid; i < total; i = i + 64u) {
        dst[to_ + i] = src[from_ + i];
    }
}

@compute @workgroup_size(64)
fn cs_phase1(@builtin(workgroup_id) wid : vec3<u32>,
             @builtin(local_invocation_index) lid : u32) {
    let ci = wid.x + wid.y * 65535u;
    if (lid == 0u) {
        wg_draw = 0u;
        if (ci < params.mode.x && lod_cut(ci, IDENTITY, 1.0)) {
            let cl = clusters[ci];
            if (in_frustum(cl.sphere.xyz, cl.sphere.w)) {
                if (occluded(cl.sphere.xyz, cl.sphere.w)) {
                    let slot = atomicAdd(&deferred.count, 1u);
                    deferred.ids[slot] = ci;
                } else {
                    wg_base = atomicAdd(&args.instance_count, cl.range.y);
                    wg_first = cl.range.x;
                    wg_count = cl.range.y;
                    wg_draw = 1u;
                }
            }
        }
    }
    workgroupBarrier();
    if (wg_draw == 1u) {
        copy_rows(lid);
    }
}

@compute @workgroup_size(64)
fn cs_phase2(@builtin(workgroup_id) wid : vec3<u32>,
             @builtin(local_invocation_index) lid : u32) {
    let slot = wid.x + wid.y * 65535u;
    if (lid == 0u) {
        wg_draw = 0u;
        if (slot < atomicLoad(&deferred.count)) {
            let ci = deferred.ids[slot];
            let cl = clusters[ci];
            if (!occluded(cl.sphere.xyz, cl.sphere.w)) {
                wg_base = atomicAdd(&args.instance_count, cl.range.y);
                wg_first = cl.range.x;
                wg_count = cl.range.y;
                wg_draw = 1u;
            }
        }
    }
    workgroupBarrier();
    if (wg_draw == 1u) {
        copy_rows(lid);
    }
}

// ---- instanced: one workgroup per (placement, cluster) ---------------------

// A cluster's bounding sphere under a placement: centre transformed, radius
// grown by the largest axis scale (1 for the rigid placements PetWorld gives).
fn placed_sphere(cl : Cluster, copy : u32) -> vec4<f32> {
    let m = placements[copy].m;
    let c = (m * vec4<f32>(cl.sphere.xyz, 1.0)).xyz;
    let s = max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
    return vec4<f32>(c, cl.sphere.w * s);
}

fn write_ids(lid : u32) {
    let atoms = params.inst.y;
    for (var i = lid; i < wg_count; i = i + 64u) {
        dst[wg_base + i] = wg_copy * atoms + perm[wg_first + i];
    }
}

@compute @workgroup_size(64)
fn cs_inst_phase1(@builtin(workgroup_id) wid : vec3<u32>,
                  @builtin(local_invocation_index) lid : u32) {
    let wi = wid.x + wid.y * 65535u;
    if (lid == 0u) {
        wg_draw = 0u;
        let k = params.mode.x;
        let copy = wi / max(k, 1u);
        let m = placements[min(copy, params.inst.x - 1u)].m;
        let s = max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
        if (wi < k * params.inst.x && lod_cut(wi % k, m, s)) {
            let cl = clusters[wi % k];
            let sp = placed_sphere(cl, copy);
            if (in_frustum(sp.xyz, sp.w)) {
                if (occluded(sp.xyz, sp.w)) {
                    let slot = atomicAdd(&deferred.count, 1u);
                    deferred.ids[slot] = wi;
                } else {
                    wg_base = atomicAdd(&args.instance_count, cl.range.y);
                    wg_first = cl.range.x;
                    wg_count = cl.range.y;
                    wg_copy = copy;
                    wg_draw = 1u;
                }
            }
        }
    }
    workgroupBarrier();
    if (wg_draw == 1u) {
        write_ids(lid);
    }
}

@compute @workgroup_size(64)
fn cs_inst_phase2(@builtin(workgroup_id) wid : vec3<u32>,
                  @builtin(local_invocation_index) lid : u32) {
    let slot = wid.x + wid.y * 65535u;
    if (lid == 0u) {
        wg_draw = 0u;
        if (slot < atomicLoad(&deferred.count)) {
            let wi = deferred.ids[slot];
            let k = params.mode.x;
            let copy = wi / k;
            let cl = clusters[wi % k];
            let sp = placed_sphere(cl, copy);
            if (!occluded(sp.xyz, sp.w)) {
                wg_base = atomicAdd(&args.instance_count, cl.range.y);
                wg_first = cl.range.x;
                wg_count = cl.range.y;
                wg_copy = copy;
                wg_draw = 1u;
            }
        }
    }
    workgroupBarrier();
    if (wg_draw == 1u) {
        write_ids(lid);
    }
}

// ---- the streamed container: pooled chunks ---------------------
//
// A `.chm.pto` frame is a few hundred chunks the CPU traversal chose, each up to
// 65536 rows resident in one pool buffer (`render/chunk_pool.py`). Every chunk
// is cut into 64-row clusters -- its rows are Morton-ordered, so a run is a
// compact blob -- whose bounding spheres were computed once at upload, in the
// payload's own units. One thread per (chunk, cluster): the sphere goes through
// the chunk's placement, then the same frustum and two-phase pyramid tests as
// the objects above. Survivors' ids (`entry << 10 | cluster`) are compacted per
// draw group; the group's indirect draw is `64 * survivors` instances.
//
// A group marked "no cull" (the Gaussian levels, and the blended ones whose
// back-to-front order is the picture) is not tested: its chunks' cluster ids
// are written in the CPU's order, compacted over the chunks the cut keeps
// (`cs_chunk_cut`), so the draw keeps the CPU's order exactly.
//
// PRD-129: the cut. The CPU plans every chunk its walk passes through -- the
// cut's chunks and their ancestors, all resident -- and `cs_chunk_cut` (one
// workgroup, before phase 1) decides which of them draw: a chunk passes iff
// its own projected error is <= tau and its parent's is > tau (Karis 2021),
// with the parent's value the minimum up its chain of planned ancestors, so
// the projected error is monotone and exactly one chunk on every path passes.
// A chunk with no planned children has error 0: it draws whenever its parent
// does not (Nanite's "the parent draws meanwhile").
//
// Storage buffers: phase 1 = chunks, spheres, ids, cargs, deferred, pyramid,
// cut = 7 of 8; the cut kernel = chunk LOD, cut, chunks, cargs = 4.

struct ChunkRecord {
    anchor : vec4<f32>,
    range  : vec4<f32>,
    rot0   : vec4<f32>,
    rot1   : vec4<f32>,
    rot2   : vec4<f32>,
    info   : vec4<u32>,   // first unit, rows, first global cluster, group | no-cull << 8
};

//: Draw groups per frame; `cargs` holds `CHUNK_GROUPS` draw-indirect records
//: (4 words each), then each group's first id.
const CHUNK_GROUPS : u32 = 8u;

@group(0) @binding(9) var<storage, read> chunk_records : array<ChunkRecord>;
@group(0) @binding(10) var<storage, read> chunk_spheres : array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> chunk_ids : array<u32>;
@group(0) @binding(12) var<storage, read_write> cargs : array<atomic<u32>>;

// One planned chunk's LOD record (`render/nanite/container.py::records`): its
// centre in the draw frame and its error (bead diameter; 0 when no child is
// planned), and the record index of its planned parent (`NO_PARENT` at a root).
struct ChunkLod {
    c    : vec4<f32>,
    link : vec4<u32>,
};

// The cut's verdict per record: x passes, y prefix of the kept no-cull
// clusters, z where its ids go (no-cull groups), w unused.
struct ChunkCut {
    keep   : u32,
    prefix : u32,
    at     : u32,
    pad    : u32,
};

@group(0) @binding(14) var<storage, read_write> chunk_cut : array<ChunkCut>;
@group(0) @binding(15) var<storage, read> chunk_lod : array<ChunkLod>;

const NO_PARENT : u32 = 0xFFFFFFFFu;
var<workgroup> wg_scan : array<u32, 256>;

// Bead pixels of record `e`'s raw error at its centre's eye depth
// (`stream.chunk_bead_pixels`). For the container, `lodp` is the view
// matrix's third row and `lodq` = (pixels per unit at depth 1, tau, depth
// floor, enabled).
fn chunk_raw_error(e : u32) -> f32 {
    let node = chunk_lod[e].c;
    if (node.w <= 0.0) { return 0.0; }
    let depth = max(-(dot(params.lodp.xyz, node.xyz) + params.lodp.w), params.lodq.z);
    return node.w * params.lodq.x / depth;
}

fn chunk_passes(e : u32) -> bool {
    if (params.lodq.w < 0.5) { return true; }
    let tau = params.lodq.y;
    if (chunk_raw_error(e) > tau) { return false; }
    // P(parent) = min over the planned ancestors: > tau iff every one is.
    var p = chunk_lod[e].link.x;
    for (var guard = 0u; guard < 64u && p != NO_PARENT; guard = guard + 1u) {
        if (chunk_raw_error(p) <= tau) { return false; }
        p = chunk_lod[p].link.x;
    }
    return true;
}

fn chunk_kept_clusters(e : u32, keep : bool) -> u32 {
    let rec = chunk_records[e];
    if (!keep || ((rec.info.w >> 8u) & 1u) == 0u) { return 0u; }
    return (rec.info.y + 63u) / 64u;
}

// One workgroup: every record's verdict, then an ordered compaction of the
// no-cull groups' kept clusters (a block-wise scan), and their instance counts.
// `cargs` tail: CHUNK_GROUPS first ids, then CHUNK_GROUPS first records.
@compute @workgroup_size(256)
fn cs_chunk_cut(@builtin(local_invocation_index) lid : u32) {
    let n = params.mode.y;
    let per = (n + 255u) / 256u;
    let lo = min(lid * per, n);
    let hi = min(lo + per, n);
    var sum = 0u;
    for (var e = lo; e < hi; e = e + 1u) {
        let keep = chunk_passes(e);
        chunk_cut[e] = ChunkCut(select(0u, 1u, keep), sum, 0u, 0u);
        sum = sum + chunk_kept_clusters(e, keep);
    }
    wg_scan[lid] = sum;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off = off << 1u) {
        var v = 0u;
        if (lid >= off) { v = wg_scan[lid - off]; }
        workgroupBarrier();
        wg_scan[lid] = wg_scan[lid] + v;
        workgroupBarrier();
    }
    let before = wg_scan[lid] - sum;
    for (var e = lo; e < hi; e = e + 1u) {
        chunk_cut[e].prefix = chunk_cut[e].prefix + before;
    }
    storageBarrier();
    for (var e = lo; e < hi; e = e + 1u) {
        let k = chunk_kept_clusters(e, chunk_cut[e].keep == 1u);
        if (k == 0u) { continue; }
        let g = chunk_records[e].info.w & 255u;
        let first = atomicLoad(&cargs[CHUNK_GROUPS * 5u + g]);
        let base = atomicLoad(&cargs[CHUNK_GROUPS * 4u + g]);
        chunk_cut[e].at = base + chunk_cut[e].prefix - chunk_cut[first].prefix;
        atomicAdd(&cargs[g * 4u + 1u], k * 64u);
    }
}

fn chunk_sphere(rec : ChunkRecord, cluster : u32) -> vec4<f32> {
    let local = chunk_spheres[rec.info.x * 16u + cluster];
    let d = local.xyz * rec.anchor.w;
    let c = rec.anchor.xyz + vec3<f32>(dot(rec.rot0.xyz, d), dot(rec.rot1.xyz, d),
                                       dot(rec.rot2.xyz, d));
    return vec4<f32>(c, local.w * rec.anchor.w + rec.range.x + rec.range.y);
}

fn chunk_append(rec : ChunkRecord, id : u32) {
    let group = rec.info.w & 255u;
    let at = atomicAdd(&cargs[group * 4u + 1u], 64u) / 64u;
    let base = atomicLoad(&cargs[CHUNK_GROUPS * 4u + group]);
    chunk_ids[base + at] = id;
}

@compute @workgroup_size(64)
fn cs_chunk_phase1(@builtin(workgroup_id) wid : vec3<u32>,
                   @builtin(local_invocation_index) lid : u32) {
    // `mode.x`: log2 of the threads per chunk, a power of two >= its clusters.
    let t = (wid.x + wid.y * 65535u) * 64u + lid;
    let e = t >> params.mode.x;
    let c = t & ((1u << params.mode.x) - 1u);
    if (e >= params.mode.y) {
        return;
    }
    let rec = chunk_records[e];
    if (c * 64u >= rec.info.y) {
        return;
    }
    let verdict = chunk_cut[e];
    if (verdict.keep == 0u) {
        return;                           // not in the cut
    }
    let id = (e << 10u) | c;
    if (((rec.info.w >> 8u) & 1u) == 1u) {
        chunk_ids[verdict.at + c] = id;   // the CPU's order, compacted over the cut
        return;
    }
    let sp = chunk_sphere(rec, c);
    if (!in_frustum(sp.xyz, sp.w)) {
        return;
    }
    if (occluded(sp.xyz, sp.w)) {
        let slot = atomicAdd(&deferred.count, 1u);
        deferred.ids[slot] = id;
        return;
    }
    chunk_append(rec, id);
}

@compute @workgroup_size(64)
fn cs_chunk_phase2(@builtin(workgroup_id) wid : vec3<u32>,
                   @builtin(local_invocation_index) lid : u32) {
    let t = (wid.x + wid.y * 65535u) * 64u + lid;
    if (t >= atomicLoad(&deferred.count)) {
        return;
    }
    let id = deferred.ids[t];
    let rec = chunk_records[id >> 10u];
    let sp = chunk_sphere(rec, id & 1023u);
    if (!occluded(sp.xyz, sp.w)) {
        chunk_append(rec, id);
    }
}
