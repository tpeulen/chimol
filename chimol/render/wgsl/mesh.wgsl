// Triangle meshes: cartoon ribbons, surfaces, sticks and tessellated spheres.
//
// Prefixed with `shading.wgsl`, which holds the uniform block and `shade()`.
// This file is only the plumbing from vertex attributes into a `Surface`.

struct VertexIn {
    // Position and normal are sint16 deltas riding a `sint16x4` (the fourth
    // component is spare; wgpu has no sint16x3). Position is relative to
    // `u.meshAnchor.xyz` at `u.meshAnchor.w` world units per step, normal
    // quantised against 32767 (Esoterica `MeshData.esh` anchor+scale).
    @location(0) dpos  : vec4<i32>,
    @location(1) dnrm  : vec4<i32>,
    @location(2) colour : vec4<f32>,
    @location(3) occlusion : f32,
};

struct VertexOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) colour     : vec4<f32>,
    @location(1) normal     : vec3<f32>,
    @location(2) viewPos    : vec3<f32>,
    @location(3) occlusion  : f32,
    // The selection halo's row flag (`vs_mask` only; 0 elsewhere).
    @location(4) @interpolate(flat) flag : u32,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    return mesh_vertex(in);
}

fn mesh_vertex(in : VertexIn) -> VertexOut {
    var out : VertexOut;
    let pos = u.meshAnchor.xyz + vec3<f32>(in.dpos.xyz) * u.meshAnchor.w;
    let world = vec4<f32>(pos, 1.0);
    out.clip      = u.mvp * world;
    out.colour    = in.colour;
    out.normal    = normalize((u.normalMatrix * vec4<f32>(vec3<f32>(in.dnrm.xyz) * (1.0 / 32767.0), 0.0)).xyz);
    out.viewPos   = (u.view * world).xyz;
    out.occlusion = clamp(in.occlusion, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4<f32> {
    var s : Surface;
    s.colour    = in.colour;
    s.normal    = in.normal;
    if (clipped(in.viewPos)) {
        discard;
    }
    s.viewPos   = in.viewPos;
    s.occlusion = in.occlusion;
    return shade(s, frontFacing);
}

// ---- PRD-128 WP2: the selection halo's mask ----------------------------------
//
// The selected rows drawn again, depth-tested against the frame they are part
// of: a fragment survives where the selected primitive *is* the visible
// surface, and writes 1 into the halo's mask (`render/halo.py`). `flag` is a
// second vertex buffer, one u32 per row, 1 for a selected row. The depth is
// nudged towards the eye by `u.clipInfo.w` so the comparison with the depth
// the same primitive wrote a moment ago is never lost to rounding (a relative
// factor: reversed-Z depth spans decades across a scene).

@vertex
fn vs_mask(in: VertexIn, @location(4) flag : u32) -> VertexOut {
    var out = mesh_vertex(in);
    out.flag = flag;
    return out;
}

struct MaskOut {
    @location(0) mask : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_mask(in: VertexOut) -> MaskOut {
    if (in.flag == 0u || clipped(in.viewPos)) {
        discard;
    }
    var out : MaskOut;
    out.mask = vec4<f32>(1.0);
    out.depth = clamp(in.clip.z * (1.0 + u.clipInfo.w), 0.0, 1.0);
    return out;
}

// PRD-128 WP8: the same surface into the order-independent targets.
@fragment
fn fs_oit(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> OitOut {
    if (clipped(in.viewPos)) {
        discard;
    }
    var s : Surface;
    s.colour    = in.colour;
    s.normal    = in.normal;
    s.viewPos   = in.viewPos;
    s.occlusion = in.occlusion;
    return oit_out(shade(s, frontFacing), in.viewPos);
}

// ---- PRD-128 WP9: caps on closed meshes ---------------------------------------
//
// A section through a closed surface leaves a hole, and through the hole the
// surface's inside -- its back faces. Where a back face is seen through a cut
// (the eye ray crossed a section plane before reaching it), it is drawn as the
// cap instead: at the plane's depth, with the plane's normal, in the surface's
// own colour. No stencil: the back faces visible through the opening are
// exactly the cap's pixels, for a closed mesh. Front faces are cut as before.
// Built as its own pipeline (`mesh_capped`) because it writes `frag_depth`,
// which an ordinary mesh must not pay for.
struct CappedOut {
    @location(0) colour : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_capped(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> CappedOut {
    var out : CappedOut;
    var s : Surface;
    s.colour    = in.colour;
    s.occlusion = in.occlusion;
    if (frontFacing || !section_caps()) {
        if (clipped(in.viewPos)) {
            discard;
        }
        s.normal  = in.normal;
        s.viewPos = in.viewPos;
        out.colour = shade(s, frontFacing);
        out.depth = in.clip.z;
        return out;
    }
    let ray = eye_ray(in.viewPos);
    let t_back = dot(in.viewPos - ray.origin, ray.dir);
    let cut = section_cut(ray.origin, ray.dir, 0.0, t_back);
    if (!cut.ok) {
        discard;                     // this back face is itself cut away
    }
    if (cut.plane < 0) {
        // Seen without crossing a plane: an ordinary back face.
        s.normal  = in.normal;
        s.viewPos = in.viewPos;
        out.colour = shade(s, frontFacing);
        out.depth = in.clip.z;
        return out;
    }
    let hit = ray.origin + ray.dir * cut.t;
    s.normal  = -u.clipPlanes[cut.plane].xyz;
    s.viewPos = hit;
    out.colour = shade(s, true);
    let clip = u.proj * vec4<f32>(hit, 1.0);
    out.depth = clip.z / clip.w;
    return out;
}
