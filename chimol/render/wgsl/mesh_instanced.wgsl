// Triangle meshes drawn N times: the same vertex layout as `mesh.wgsl`, plus
// a per-instance transform (and optional colour) read from a storage buffer
// by `instance_index`. This is the gigastructure seam: a prototype's mesh is
// uploaded once and `draw_indexed(count, N)` places every copy -- an
// assembly's operators, a symmetry expansion, thirty copies of a pore.
//
// Prefixed with `shading.wgsl` (the uniform block and `shade()`).

struct Instance {
    m      : mat4x4<f32>,
    colour : vec4<f32>,   // a < 0 : keep the vertex colour
};

@group(1) @binding(0) var<storage, read> instances : array<Instance>;

struct VertexIn {
    // Position/normal are sint16 deltas riding `sint16x4` (w spare); decoded
    // against `u.meshAnchor` (see mesh.wgsl). The decode is in LOCAL space;
    // the instance transform below then places the copy.
    @location(0) dpos     : vec4<i32>,
    @location(1) dnrm     : vec4<i32>,
    @location(2) colour   : vec4<f32>,
    @location(3) occlusion : f32,
};

struct VertexOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) colour     : vec4<f32>,
    @location(1) normal     : vec3<f32>,
    @location(2) viewPos    : vec3<f32>,
    @location(3) occlusion  : f32,
};

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) iid: u32) -> VertexOut {
    var out : VertexOut;
    let inst  = instances[iid];
    let pos   = u.meshAnchor.xyz + vec3<f32>(in.dpos.xyz) * u.meshAnchor.w;
    let world = inst.m * vec4<f32>(pos, 1.0);
    let nrm   = vec3<f32>(in.dnrm.xyz) * (1.0 / 32767.0);
    // Rigid (or uniformly scaled) instance transforms: the upper 3x3 carries
    // the normal. A sheared instance would need the inverse transpose.
    let n     = (inst.m * vec4<f32>(nrm, 0.0)).xyz;
    out.clip      = u.mvp * world;
    out.colour    = select(in.colour, inst.colour, inst.colour.a >= 0.0);
    out.normal    = normalize((u.normalMatrix * vec4<f32>(n, 0.0)).xyz);
    out.viewPos   = (u.view * world).xyz;
    out.occlusion = clamp(in.occlusion, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4<f32> {
    // The section test (PRD-128 WP9: every shader that draws geometry).
    if (clipped(in.viewPos)) {
        discard;
    }
    var s : Surface;
    s.colour    = in.colour;
    s.normal    = in.normal;
    s.viewPos   = in.viewPos;
    s.occlusion = in.occlusion;
    return shade(s, frontFacing);
}
