// Nanite's cut and cull for mesh clusters (PRD-129 N3, `render/mesh_cull.py`).
//
// The mesh's cluster DAG (`geometry/clusters.py`, N2) is uploaded once: every
// level's vertex rows in one vertex buffer, every cluster's triangles in one
// index buffer (`src`). Per frame, one workgroup per cluster:
//
//   cut      the cluster is drawn iff projected_error(own) <= tau <
//            projected_error(parent) (Karis 2021). A cluster's own values are
//            the group it was simplified from, its parent values the group it
//            is simplified in, so a whole group switches at once and its
//            locked boundary meets the neighbours' -- no cracks;
//   frustum  its bounding sphere against the six planes;
//   compact  a survivor reserves its index count in the indirect draw and the
//            workgroup copies its indices to `dst`.
//
// One `drawIndexedIndirect` of `dst` draws every surviving cluster with the
// ordinary mesh pipeline. Nothing is read back.
//
// Storage buffers: clusters, src, dst, args = 4 of 8.

struct Params {
    planes : array<vec4<f32>, 6>,   // inside if n.c + d >= -r
    lodp   : vec4<f32>,             // eye (draw space), tau (pixels)
    lodq   : vec4<f32>,             // pixels per unit at distance 1, ortho, near clamp, enabled
    mode   : vec4<u32>,             // clusters
};

struct MeshCluster {
    bounds : vec4<f32>,   // culling sphere (draw space)
    own    : vec4<f32>,   // LOD sphere of the group it was made from
    parent : vec4<f32>,   // LOD sphere of the group it is simplified in
    err    : vec4<f32>,   // x own error, y parent error (object units)
    range  : vec4<u32>,   // x first index, y index count
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> clusters : array<MeshCluster>;
@group(0) @binding(2) var<storage, read> src : array<u32>;
@group(0) @binding(3) var<storage, read_write> dst : array<u32>;
// drawIndexedIndirect: indexCount (atomic), instanceCount, firstIndex, baseVertex, firstInstance.
@group(0) @binding(4) var<storage, read_write> args : array<atomic<u32>>;

var<workgroup> wg_take  : u32;
var<workgroup> wg_base  : u32;

fn lod_pixels(sphere : vec4<f32>, err : f32) -> f32 {
    if (err <= 0.0) { return 0.0; }
    if (err >= 1e37) { return 3.0e38; }
    if (params.lodq.y > 0.5) { return err * params.lodq.x; }
    let d = length(sphere.xyz - params.lodp.xyz) - sphere.w;
    if (d <= params.lodq.z) { return 3.0e38; }
    return err * params.lodq.x / d;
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

@compute @workgroup_size(64)
fn cs_mesh_cut(@builtin(workgroup_id) wid : vec3<u32>,
               @builtin(local_invocation_index) lid : u32) {
    let ci = wid.x + wid.y * 65535u;
    if (lid == 0u) {
        var take = 0u;
        var base = 0u;
        if (ci < params.mode.x) {
            let cl = clusters[ci];
            var cut = true;
            if (params.lodq.w > 0.5) {
                let tau = params.lodp.w;
                cut = lod_pixels(cl.own, cl.err.x) <= tau && lod_pixels(cl.parent, cl.err.y) > tau;
            }
            if (cut && in_frustum(cl.bounds.xyz, cl.bounds.w)) {
                base = atomicAdd(&args[0], cl.range.y);
                take = 1u;
            }
        }
        wg_take = take;
        wg_base = base;
    }
    // (A barrier, and the verdict made uniform for the whole workgroup.)
    let take = workgroupUniformLoad(&wg_take);
    if (take == 0u) {
        return;
    }
    let cl = clusters[ci];
    let base = wg_base;
    for (var i = lid; i < cl.range.y; i = i + 64u) {
        dst[base + i] = src[cl.range.x + i];
    }
}
