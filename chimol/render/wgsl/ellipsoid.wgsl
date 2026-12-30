// Thermal ellipsoids: one analytic ellipsoid per atom, from its
// ANISOU tensor, drawn as two triangles like the sphere impostor.
//
// The ellipsoid is the unit sphere through the matrix whose columns are its
// three semi-axes (orthogonal: the tensor's eigenvectors, each scaled by the
// square root of its eigenvalue and the probability level). The ray is taken
// into that sphere's frame -- a division by each axis length squared along
// the axis, since the columns are orthogonal -- intersected there with the
// sphere's closest-approach formula, and the normal brought back as the
// inverse transpose: sum(local_i / |a_i|^2 * a_i).
//
// The quad is the exact screen rectangle of the bounding sphere of the
// longest semi-axis (`sphere_quad_corner`), conservative for any orientation.

struct InstanceIn {
    @location(0) centre : vec4<f32>,    // xyz, w unused
    @location(1) axis0  : vec4<f32>,    // xyz semi-axis, w unused
    @location(2) axis1  : vec4<f32>,
    @location(3) axis2  : vec4<f32>,
    @location(4) colour : vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) colour     : vec4<f32>,
    @location(1) centreView : vec3<f32>,
    @location(2) cornerView : vec3<f32>,
    @location(3) a0 : vec3<f32>,
    @location(4) a1 : vec3<f32>,
    @location(5) a2 : vec3<f32>,
};

struct FragOut {
    @location(0) colour : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex : u32, inst : InstanceIn) -> VertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let rot = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    var out : VertexOut;
    out.centreView = (u.view * vec4<f32>(inst.centre.xyz, 1.0)).xyz;
    out.a0 = rot * inst.axis0.xyz;
    out.a1 = rot * inst.axis1.xyz;
    out.a2 = rot * inst.axis2.xyz;
    let reach = max(max(length(out.a0), length(out.a1)), length(out.a2));
    out.cornerView = sphere_quad_corner(out.centreView, reach, corners[vertexIndex]);
    out.clip = u.proj * vec4<f32>(out.cornerView, 1.0);
    out.colour = inst.colour;
    return out;
}

@fragment
fn fs_main(in : VertexOut) -> FragOut {
    let ray = eye_ray(in.cornerView);
    let l0 = max(dot(in.a0, in.a0), 1e-20);
    let l1 = max(dot(in.a1, in.a1), 1e-20);
    let l2 = max(dot(in.a2, in.a2), 1e-20);
    // Into the unit sphere's frame.
    let rel = ray.origin - in.centreView;
    let o = vec3<f32>(dot(rel, in.a0) / l0, dot(rel, in.a1) / l1, dot(rel, in.a2) / l2);
    let d = vec3<f32>(dot(ray.dir, in.a0) / l0, dot(ray.dir, in.a1) / l1,
                      dot(ray.dir, in.a2) / l2);
    let dd = max(dot(d, d), 1e-20);
    let tc = -dot(o, d) / dd;
    let m = o + d * tc;
    let h2 = (1.0 - dot(m, m)) / dd;
    if (h2 < 0.0) {
        discard;
    }
    let t = tc - sqrt(h2);
    if (t <= 0.0) {
        discard;
    }
    let hit = ray.origin + ray.dir * t;
    if (clipped(hit)) {
        discard;
    }
    let local = o + d * t;
    let normal = normalize(in.a0 * (local.x / l0) + in.a1 * (local.y / l1)
                           + in.a2 * (local.z / l2));
    var s : Surface;
    s.colour = in.colour;
    s.normal = normal;
    s.viewPos = hit;
    s.occlusion = 0.0;
    let clip = u.proj * vec4<f32>(hit, 1.0);
    var out : FragOut;
    out.colour = shade(s, true);
    out.depth = clip.z / clip.w;
    return out;
}
