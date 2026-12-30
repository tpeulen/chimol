// Multi-direction ambient shadowing, baked: `render/multishadow.py`.
//
// For each of N directions (a spherical Fibonacci set), the scene's spheres are
// splatted into a height map seen from that direction -- the nearest surface
// toward the light per texel, `atomicMax` on the height's float bits (all
// positive, so the bit order is the number order; WebGPU has 32-bit atomics
// only). Each point then asks, per direction, whether anything in the map
// stands above it: lit when its own height is within the bias of the map's.
// Weighted by the cosine to its normal and summed over the directions, that is
// the fraction of the sky the point sees -- ambient shadowing, computed once
// per geometry (it does not depend on the camera) and baked like the cheaper
// estimate it replaces.
//
// Storage buffers: spheres, points, normals, directions, maps, accumulator = 6.

struct Info {
    centre : vec4<f32>,   // xyz the map's centre, w its half extent R
    counts : vec4<u32>,   // x spheres, y points, z map size M, w directions in this batch
    params : vec4<f32>,   // x depth bias (world), y texel size, zw spare
};

@group(0) @binding(0) var<uniform> info : Info;
@group(0) @binding(1) var<storage, read> spheres : array<vec4<f32>>;   // xyz centre, w radius
@group(0) @binding(2) var<storage, read> points : array<vec4<f32>>;    // xyz, w own radius (0: a vertex)
@group(0) @binding(3) var<storage, read> normals : array<vec4<f32>>;   // xyz unit normal
@group(0) @binding(4) var<storage, read> dirs : array<vec4<f32>>;      // toward the light, unit
@group(0) @binding(5) var<storage, read_write> maps : array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> acc : array<vec2<f32>>; // lit weight, weight

//: The most texels a sphere's footprint may span per axis. A sphere bigger
//: than this in the map is clipped to it (its centre stays exact).
const MAX_FOOTPRINT : i32 = 24;

fn basis(d : vec3<f32>) -> mat3x3<f32> {
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(d.y) > 0.9) {
        up = vec3<f32>(1.0, 0.0, 0.0);
    }
    let u = normalize(cross(up, d));
    let w = cross(d, u);
    return mat3x3<f32>(u, w, d);
}

// (map x, map y, height toward the light) of a point, x/y in texels.
fn to_map(p : vec3<f32>, b : mat3x3<f32>) -> vec3<f32> {
    let rel = p - info.centre.xyz;
    let r = info.centre.w;
    let t = info.params.y;
    return vec3<f32>((dot(rel, b[0]) + r) / t, (dot(rel, b[1]) + r) / t, dot(rel, b[2]));
}

@compute @workgroup_size(64)
fn cs_clear(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x + gid.y * 4194240u;  // rows of 65535 workgroups of 64
    let m = info.counts.z;
    if (i < info.counts.w * m * m) {
        atomicStore(&maps[i], 0u);
    }
}

@compute @workgroup_size(64)
fn cs_splat(@builtin(global_invocation_id) gid : vec3<u32>) {
    let s = gid.x;
    let k = gid.y;
    if (s >= info.counts.x || k >= info.counts.w) {
        return;
    }
    let sphere = spheres[s];
    let b = basis(dirs[k].xyz);
    let c = to_map(sphere.xyz, b);
    let t = info.params.y;
    let rt = sphere.w / t;
    let m = i32(info.counts.z);
    let reach = min(i32(ceil(rt)), MAX_FOOTPRINT);
    let cx = i32(floor(c.x));
    let cy = i32(floor(c.y));
    let base = k * info.counts.z * info.counts.z;
    for (var ty = cy - reach; ty <= cy + reach; ty = ty + 1) {
        if (ty < 0 || ty >= m) { continue; }
        for (var tx = cx - reach; tx <= cx + reach; tx = tx + 1) {
            if (tx < 0 || tx >= m) { continue; }
            let dx = (f32(tx) + 0.5 - c.x) * t;
            let dy = (f32(ty) + 0.5 - c.y) * t;
            let rest = sphere.w * sphere.w - dx * dx - dy * dy;
            if (rest < 0.0) { continue; }
            let top = c.z + sqrt(rest) + info.centre.w + 1.0;   // > 0: its bits sort as it does
            atomicMax(&maps[base + u32(ty) * info.counts.z + u32(tx)], bitcast<u32>(top));
        }
    }
}

@compute @workgroup_size(64)
fn cs_test(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x + gid.y * 4194240u;  // rows of 65535 workgroups of 64
    if (i >= info.counts.y) {
        return;
    }
    let point = points[i];
    let n = normals[i].xyz;
    let m = i32(info.counts.z);
    var lit = 0.0;
    var total = 0.0;
    for (var k = 0u; k < info.counts.w; k = k + 1u) {
        let d = dirs[k].xyz;
        let weight = max(dot(n, d), 0.0);
        if (weight <= 0.0) {
            continue;
        }
        // A sphere asks about its own cap toward the light; a vertex is on
        // its surface already.
        let p = point.xyz + d * point.w;
        let q = to_map(p, basis(d));
        let tx = clamp(i32(floor(q.x)), 0, m - 1);
        let ty = clamp(i32(floor(q.y)), 0, m - 1);
        let stored = atomicLoad(&maps[k * info.counts.z * info.counts.z
                                      + u32(ty) * info.counts.z + u32(tx)]);
        var open = 1.0;
        if (stored != 0u) {
            let height = bitcast<f32>(stored) - info.centre.w - 1.0;
            if (q.z + info.params.x < height) {
                open = 0.0;
            }
        }
        lit = lit + weight * open;
        total = total + weight;
    }
    let prev = acc[i];
    acc[i] = vec2<f32>(prev.x + lit, prev.y + total);
}
