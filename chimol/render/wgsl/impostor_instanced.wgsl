// Instanced sphere impostors: draws N copies of M prototype atoms in ONE draw call.
//
// Prefixed with `shading.wgsl` (the uniform block and `shade()`).
// @group(0): Shared Uniforms (u.mvp, u.view, u.proj, u.normalMatrix, u.flags)
// @group(1) @binding(0): instances: array<Instance> (transforms, colours, phase)
// @group(1) @binding(1): atoms: array<AtomIn> (centre, radius, colour, occlusion)

struct Instance {
    m      : mat4x4<f32>,
    colour : vec4<f32>,   // a < 0: keep prototype atom colour
    phase  : f32,
    pad0   : f32,
    pad1   : f32,
    pad2   : f32,
};

struct AtomIn {
    sphere    : vec4<f32>,  // xyz local centre, w radius
    colour    : vec4<f32>,
    occlusion : f32,
    pad0      : f32,
    pad1      : f32,
    pad2      : f32,
};

@group(1) @binding(0) var<storage, read> instances : array<Instance>;
@group(1) @binding(1) var<storage, read> atoms     : array<AtomIn>;
// PRD-128 WP4: the GPU cull's compacted list of surviving `copy * M + atom`
// ids, read by `vs_culled` only (so `vs_main`'s pipeline need not bind it).
@group(1) @binding(2) var<storage, read> visible   : array<u32>;

struct VertexOut {
    @builtin(position) clip  : vec4<f32>,
    @location(0) colour      : vec4<f32>,
    @location(1) centreView  : vec3<f32>,
    @location(2) radiusView  : f32,
    @location(3) cornerView  : vec3<f32>,
    @location(4) occlusion   : f32,
};

const QUAD_GROWTH : f32 = 1.5;

struct FragOut {
    @location(0) colour : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) iid : u32,
) -> VertexOut {
    return impostor_vertex(vertexIndex, iid);
}

// The same sphere, for an instance the GPU cull kept: the draw is indirect
// and `instance_index` counts the survivors, not the copies x atoms.
@vertex
fn vs_culled(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) slot : u32,
) -> VertexOut {
    return impostor_vertex(vertexIndex, visible[slot]);
}

fn impostor_vertex(vertexIndex : u32, iid : u32) -> VertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vertexIndex];

    let n_atoms = u32(u.meshAnchor.x);
    let copy_id = iid / max(n_atoms, 1u);
    let atom_id = iid % max(n_atoms, 1u);

    let inst = instances[copy_id];
    let atom = atoms[atom_id];

    let local_pos = atom.sphere.xyz;
    let world_pos = (inst.m * vec4<f32>(local_pos, 1.0)).xyz;
    let centreView = (u.view * vec4<f32>(world_pos, 1.0)).xyz;

    var radiusView = atom.sphere.w;
    if (u.flags.w <= 0.5) {
        radiusView = atom.sphere.w * max(-centreView.z, 1e-3) / max(u.flags.z, 1e-6);
    }

    var out : VertexOut;
    out.cornerView = sphere_quad_corner(centreView, radiusView, corner);
    out.clip       = u.proj * vec4<f32>(out.cornerView, 1.0);
    out.colour     = select(atom.colour, inst.colour, inst.colour.a >= 0.0);
    out.centreView = centreView;
    out.radiusView = radiusView;
    out.occlusion  = clamp(atom.occlusion, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> FragOut {
    // The same hit and the same colour as `impostor.wgsl` (the shading
    // prelude's `impostor_hit` / `impostor_colour`): the copies of an instanced
    // assembly must look like the object they are copies of.
    let h = sphere_surface(in.cornerView, in.centreView, in.radiusView);
    if (!h.ok) {
        discard;
    }
    let clip = u.proj * vec4<f32>(h.hit, 1.0);
    var out : FragOut;
    out.colour = impostor_colour(h.hit, h.normal, in.colour, in.occlusion);
    out.depth  = clip.z / clip.w;
    return out;
}
