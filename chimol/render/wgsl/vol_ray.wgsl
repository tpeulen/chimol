// Raymarching a `.tomo.pto` brick: direct volume rendering, front to back.
//
// The tile's box is drawn as 36 vertices (six faces of two triangles); the
// fragment takes the eye ray through its fragment's interpolated world
// position (perspective-correct varyings), intersects it with the box, and
// marches it sample by sample.
//
// The tiles do NOT draw into the frame: they draw into the volume's
// offscreen accumulation texture (see `_draw_volume_rays`), which the
// composite pass (`vol_composite.wgsl`) turns into picture pixels once, so
// the ray modes are exact across tiles:
//
//   * MIP (`u.chunkRange.w >= 0.5`) outputs the tile's local maximum as a
//     raw normalized value (rgb = a = s). The accumulation pass blends MAX,
//     so N tiles along one ray reduce to the true whole-volume maximum, and
//     the LUT and gamma are applied once in the composite pass. The old
//     inline path applied the LUT per tile and src-alpha blended the
//     results -- compositing LUT(max1) over LUT(max2) instead of taking
//     the max -- which is what held GPU-vs-reference NCC at 0.24.
//   * Composite (w < 0.5) alpha-composites front to back inside the tile
//     (Zwicker 2002) and outputs straight rgba; tiles are sorted
//     back-to-front by the CPU so the pass's src-alpha blend composites
//     them in the right order.
//
// The same uniform fields as `vol_slice.wgsl`:
//
//   u.meshAnchor.xyz      tile world lo (scene-anchor relative)
//   u.chunkRot[0].xyz     tile world extent
//   u.chunkRot[1].xyz     voxel world size
//   u.chunkRange.xy       value lo, value span
//   u.chunkRange.z        the step budget this frame (the motion knob:
//                         coarser while orbiting, full at rest)
//   u.chunkRange.w        mode: 0 = composite, 1 = MIP (raw max)
//
// The ray is built from the fragment's world position through the rigid
// view matrix: the view rotation's transpose maps the view-space direction
// back to world, and the eye sits at `R^T * (-t)` (both derivable from
// `back @ r @ t`, the CPU's `view_matrix` product).
//
// No 3-D texture mips are used: the *container's* levels are the mips, and
// the traversal has already chosen one by screen error. Marching happens in
// world space so anisotropic voxel steps are honest along every axis.
//
// `textureSampleLevel` in the loops, never `textureSample`: neighbouring rays
// take different numbers of steps, so there is no gradient between them, and
// Direct3D and the browsers refuse such a shader.

const MAX_STEPS = 384;

struct RayOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) world : vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> RayOut {
    // Six faces, two triangles, three corners each -- a unit cube per index.
    var corners = array<vec3<f32>, 36>(
        // x faces
        vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 1.0),
        vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 0.0),
        // y faces
        vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 1.0),
        vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 1.0),
        // z faces
        vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 1.0),
        vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 1.0, 0.0),
    );
    let lo = u.meshAnchor.xyz;
    var out : RayOut;
    out.world = lo + corners[vi] * u.chunkRot[0].xyz;
    out.clip = u.mvp * vec4<f32>(out.world, 1.0);
    return out;
}

@group(1) @binding(0) var brick : texture_3d<f32>;
@group(1) @binding(1) var brickSampler : sampler;
@group(1) @binding(2) var lut : texture_2d<f32>;
@group(1) @binding(3) var lutSampler : sampler;
// PRD-128 WP12: the brick's macrocells -- per CELL^3 block, the smallest and
// largest value a sample inside it can take (`render/vol_skip.py`).
@group(1) @binding(4) var cells : texture_3d<f32>;

// Where the ray leaves the macrocell holding `p`, and that cell's (min, max).
// `u.chunkRot[2]`: x v_on, y v_off (the values the transfer function gives
// any opacity), z voxels per cell, w 1 to skip.
struct Cell {
    range : vec2<f32>,
    exit  : f32,
};

fn cell_at(p : vec3<f32>, eye : vec3<f32>, dir : vec3<f32>, lo : vec3<f32>,
           voxel : vec3<f32>) -> Cell {
    let size = voxel * u.chunkRot[2].z;
    let dims = vec3<i32>(textureDimensions(cells));
    let ijk = clamp(vec3<i32>(floor((p - lo) / size)), vec3<i32>(0), dims - vec3<i32>(1));
    var c : Cell;
    c.range = textureLoad(cells, ijk, 0).rg;
    let cellLo = lo + vec3<f32>(ijk) * size;
    let cellHi = cellLo + size;
    // All three axes at once: `dir[a]` with a loop's `a` is refused by Direct3D's
    // compiler. An axis the ray does not move along never ends the cell.
    let moves = abs(dir) > vec3<f32>(1e-9);
    let face = select(cellLo, cellHi, dir > vec3<f32>(0.0));
    let leaves = select(vec3<f32>(1e30), (face - eye) / select(vec3<f32>(1.0), dir, moves), moves);
    c.exit = min(min(leaves.x, leaves.y), min(leaves.z, 1e30));
    return c;
}

// The next sample index on the march's own lattice at or past `t`, so a skip
// lands exactly on a sample the unskipped march would also have taken.
fn next_sample(t : f32, t0 : f32, dt : f32, i : i32) -> i32 {
    return max(i + 1, i32(ceil((t - t0) / dt - 0.5)));
}

@fragment
fn fs_main(in : RayOut) -> @location(0) vec4<f32> {
    let lo = u.meshAnchor.xyz;
    let extent = u.chunkRot[0].xyz;
    let voxel = max(u.chunkRot[1].xyz, vec3<f32>(1e-9));

    // The eye ray: the view matrix is rigid, so the world direction of a view
    // vector is the transpose of the rotation applied to it, and the eye sits
    // at the world point that maps to the view origin, `R^T * (-t)`.
    let viewPos = (u.view * vec4<f32>(in.world, 1.0)).xyz;
    let rotation = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    let world3 = transpose(rotation);
    let dir = normalize(world3 * normalize(viewPos));
    let eye = world3 * (-u.view[3].xyz);

    // Slab intersection with the tile box, all three axes at once (see `cell_at`).
    let ro = eye - lo;
    let moves = abs(dir) >= vec3<f32>(1e-9);
    let outside = (ro < vec3<f32>(0.0)) | (ro > extent);
    if (any(outside & !moves)) {
        return vec4<f32>(0.0);
    }
    let along = select(vec3<f32>(1.0), dir, moves);
    let one = -ro / along;
    let other = (extent - ro) / along;
    let near = select(vec3<f32>(0.0), min(one, other), moves);
    let far = select(vec3<f32>(1e30), max(one, other), moves);
    let t0 = max(max(near.x, near.y), max(near.z, 0.0));
    let t1 = min(min(far.x, far.y), min(far.z, 1e30));
    if (t1 <= t0) {
        return vec4<f32>(0.0);
    }

    // The step: a voxel's diagonal is the finest honest step; the budget set
    // by the frame coarsens it while the camera moves.
    let stepVoxel = min(min(voxel.x, voxel.y), voxel.z) * 1.2;
    var steps = i32(clamp((t1 - t0) / stepVoxel, 1.0, min(u.chunkRange.z, f32(MAX_STEPS))));
    let dt = (t1 - t0) / f32(steps);

    // The section planes cut the march at its midpoint (view-space test,
    // like every other fragment).
    let mid = eye + dir * (t0 + (t1 - t0) * 0.5);
    let midView = (u.view * vec4<f32>(mid, 1.0)).xyz;
    if (clipped(midView)) {
        return vec4<f32>(0.0);
    }

    // **MIP mode** (`u.chunkRange.w >= 0.5`): the maximum density
    // along each viewing ray. Raw output: the accumulation
    // pass's MAX blend reduces N tiles along the ray to the true maximum,
    // and `vol_composite.wgsl` applies the transfer function and gamma
    // exactly once.
    if (u.chunkRange.w >= 0.5) {
        var maxS = 0.0;
        var i = 0;
        // Checked once per cell: until the ray leaves a cell that had to be
        // marched, its samples are taken without asking again.
        var checkedUntil = -1e30;
        loop {
            if (i >= steps) {
                break;
            }
            let t = t0 + dt * (f32(i) + 0.5);
            let p = eye + dir * t;
            var next = i + 1;
            if (u.chunkRot[2].w > 0.5 && t >= checkedUntil) {
                // A cell whose largest value cannot beat the maximum so far
                // cannot change it.
                let c = cell_at(p, eye, dir, lo, voxel);
                if (c.range.y <= maxS) {
                    next = next_sample(c.exit, t0, dt, i);
                } else {
                    checkedUntil = c.exit;
                }
            }
            if (next == i + 1) {
                let uvw = clamp((p - lo) / max(extent, vec3<f32>(1e-9)),
                                vec3<f32>(0.0), vec3<f32>(1.0));
                maxS = max(maxS, textureSampleLevel(brick, brickSampler, uvw, 0.0).r);
            }
            i = next;
        }
        return vec4<f32>(vec3<f32>(maxS), maxS);
    }

    // **Composite mode**: front-to-back alpha compositing (Zwicker 2002).
    // Tiles are sorted back-to-front by the CPU, so this pass's src-alpha
    // blend chains the tiles' slabs in order.
    var accum = vec4<f32>(0.0);
    var i = 0;
    var checkedUntil = -1e30;
    loop {
        if (i >= steps) {
            break;
        }
        let t = t0 + dt * (f32(i) + 0.5);
        let p = eye + dir * t;
        if (u.chunkRot[2].w > 0.5 && t >= checkedUntil) {
            // A cell whose every sample is outside the transfer function's
            // opaque values adds nothing: step to its far face.
            let c = cell_at(p, eye, dir, lo, voxel);
            if (c.range.y < u.chunkRot[2].x || c.range.x > u.chunkRot[2].y) {
                i = next_sample(c.exit, t0, dt, i);
                continue;
            }
            checkedUntil = c.exit;
        }
        let uvw = clamp((p - lo) / max(extent, vec3<f32>(1e-9)),
                        vec3<f32>(0.0), vec3<f32>(1.0));
        let s = textureSampleLevel(brick, brickSampler, uvw, 0.0).r;
        var colour = textureSampleLevel(lut, lutSampler, vec2<f32>(clamp(s, 0.0, 1.0), 0.5), 0.0);
        let a = colour.a;
        if (u.chunkRot[1].w > 0.5 && a > 0.002) {
            // PRD-128 WP12: gradient lighting. The normal is the density's
            // falling direction (central differences, one voxel each way),
            // turned into view space; the key light as the shader rig has it,
            // two-sided -- a cloud has no inside to be dark from.
            let h = 1.0 / vec3<f32>(textureDimensions(brick));
            let gx = textureSampleLevel(brick, brickSampler, uvw + vec3<f32>(h.x, 0.0, 0.0), 0.0).r
                   - textureSampleLevel(brick, brickSampler, uvw - vec3<f32>(h.x, 0.0, 0.0), 0.0).r;
            let gy = textureSampleLevel(brick, brickSampler, uvw + vec3<f32>(0.0, h.y, 0.0), 0.0).r
                   - textureSampleLevel(brick, brickSampler, uvw - vec3<f32>(0.0, h.y, 0.0), 0.0).r;
            let gz = textureSampleLevel(brick, brickSampler, uvw + vec3<f32>(0.0, 0.0, h.z), 0.0).r
                   - textureSampleLevel(brick, brickSampler, uvw - vec3<f32>(0.0, 0.0, h.z), 0.0).r;
            let g = vec3<f32>(gx, gy, gz) / voxel;
            if (dot(g, g) > 1e-12) {
                let rotation3 = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
                let n = normalize(rotation3 * (-g));
                let l = normalize(u.lightDir.xyz);
                let lambert = abs(dot(n, l));
                colour = vec4<f32>(colour.rgb * (0.35 + 0.65 * lambert), colour.a);
            }
        }
        if (a > 0.002) {
            let w = (1.0 - accum.a) * a;
            accum = vec4<f32>(accum.rgb + colour.rgb * w, accum.a + w);
        }
        i = i + 1;
        if (accum.a > 0.985) {
            break;
        }
    }
    if (accum.a <= 0.002) {
        discard;
    }
    return vec4<f32>(accum.rgb / max(accum.a, 1e-4), accum.a);
}
