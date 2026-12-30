// Hierarchical depth: the *farthest* surface standing in each screen tile.
//
// What it is for
// --------------
// Viewed from inside a cell, a frame is not primitive-bound and it is not
// shading-bound -- it is bound by rasterising atoms that nothing will ever
// see. Measured on the spine-head container at 60 A: 1.34 million atoms, each
// about a hundred pixels across, ten billion fragments, ~1 s a frame -- and
// with the fragment shader reduced to a constant colour and its `discard`
// removed it was still 0.8 s. The cost *is* the coverage. No shading trick
// touches it; the atoms have to not be drawn.
//
// Which is the published answer for this exact scene: cellVIEW (Le Muzic et
// al. 2015) renders thirty billion atoms by pairing a two-pass early-Z
// pipeline with conservative occlusion culling, and Mol*'s Mesoscale Explorer
// lists occlusion culling beside LOD and instancing for the same reason. This
// is the depth half of it.
//
// The reduction
// -------------
// One workgroup per tile; the 64 threads stride over the tile's pixels, then
// reduce in shared memory. The result is one f32 per tile, read back by the
// CPU and used *next* frame -- the temporal-coherence trick, again cellVIEW's:
// last frame's depth is a near-perfect predictor of this frame's when the
// camera has moved a fraction of a degree, and it costs no extra geometry pass.
//
// Reversed-Z, so a *larger* depth is *nearer* and the farthest occluder in a
// tile is the `min`. A chunk whose nearest corner is behind that minimum is
// behind every surface already standing in the tile, and can be dropped.
// An empty tile reduces to the cleared 0.0, which is behind everything and
// therefore occludes nothing -- the safe direction.

@group(0) @binding(0) var depthTex : texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> tiles : array<f32>;
//: ``(surface width, surface height, grid width, grid height)``.
@group(0) @binding(2) var<uniform> cfg : vec4<u32>;

var<workgroup> scratch : array<f32, 64>;

//: Larger than any depth, so a tile with no pixels reduces to "no occluder".
const NOTHING : f32 = 1.0e30;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz(@builtin(workgroup_id) wid : vec3<u32>,
          @builtin(local_invocation_index) lid : u32) {
    let w = cfg.x;
    let h = cfg.y;
    let gw = cfg.z;
    let gh = cfg.w;
    if (wid.x >= gw || wid.y >= gh) {
        return;
    }
    // Tile bounds by integer division of the surface, so the tiles tile it
    // exactly however the window is sized -- no rounding leaves a seam of
    // pixels no tile owns, which would read as an occluder that is not there.
    let x0 = (wid.x * w) / gw;
    let x1 = ((wid.x + 1u) * w) / gw;
    let y0 = (wid.y * h) / gh;
    let y1 = ((wid.y + 1u) * h) / gh;

    var best = NOTHING;
    var y = y0 + (lid / 8u);
    loop {
        if (y >= y1) { break; }
        var x = x0 + (lid % 8u);
        loop {
            if (x >= x1) { break; }
            best = min(best, textureLoad(depthTex, vec2<i32>(i32(x), i32(y)), 0));
            x = x + 8u;
        }
        y = y + 8u;
    }
    scratch[lid] = best;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lid < stride) {
            scratch[lid] = min(scratch[lid], scratch[lid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid == 0u) {
        let reduced = scratch[0];
        tiles[wid.y * gw + wid.x] = select(reduced, 0.0, reduced > 1.0e29);
    }
}
