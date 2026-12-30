// Line geometry: the `lines` and `ribbon` representations, and measurement
// dashes.
//
// Unlit on purpose. A line's vertex normal is whatever the builder happened to
// leave in the array -- there is no surface to orient -- so lighting it makes
// the wireframe flicker as the camera turns. It still takes the depth cue, or a
// wireframe floats in front of the molecule it belongs to.

struct VertexIn {
    @location(0) position : vec3<f32>,
    @location(1) colour   : vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) colour     : vec4<f32>,
    @location(1) viewPos    : vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out : VertexOut;
    let world = vec4<f32>(in.position, 1.0);
    out.clip    = u.mvp * world;
    out.viewPos = (u.view * world).xyz;
    out.colour  = in.colour;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // The section test.
    if (clipped(in.viewPos)) {
        discard;
    }
    return shade_unlit(in.colour, in.viewPos);
}

// ---- PRD-128 WP11: wide lines -------------------------------------------------
//
// A line-list primitive is one pixel wide whatever `line_width` says (WebGPU
// has no wide lines), so a line wider than a pixel is drawn as a screen-space
// quad per segment: both ends projected, offset across the segment's screen
// direction by half the width, and along it by half the width too (square
// caps, which close the joints of a polyline at these widths). The offset is
// scaled by each end's w, so depth stays perspective-correct.
// `u.chunkRange`: x the width in drawn pixels, zw NDC per pixel.

struct WideIn {
    @location(0) a      : vec3<f32>,
    @location(1) colourA : vec4<f32>,
    @location(2) b      : vec3<f32>,
    @location(3) colourB : vec4<f32>,
};

// One corner of a segment's quad: `corner` 0..3 is (end, side) of a
// four-vertex strip, end in bit 1 and side in bit 0.
fn wide_corner(corner: u32, a: vec3<f32>, colourA: vec4<f32>,
               b: vec3<f32>, colourB: vec4<f32>) -> VertexOut {
    let e = vec2<f32>(f32(corner >> 1u), select(-1.0, 1.0, (corner & 1u) == 1u));
    var ca = u.mvp * vec4<f32>(a, 1.0);
    var cb = u.mvp * vec4<f32>(b, 1.0);
    // An end behind the eye is pulled onto the near side along the segment,
    // or its projection flips through infinity.
    let eps = 1e-5;
    if (ca.w < eps && cb.w >= eps) {
        ca = mix(ca, cb, (eps - ca.w) / (cb.w - ca.w));
    } else if (cb.w < eps && ca.w >= eps) {
        cb = mix(cb, ca, (eps - cb.w) / (ca.w - cb.w));
    }
    let pxPerNdc = 1.0 / max(u.chunkRange.zw, vec2<f32>(1e-9));
    let sa = ca.xy / ca.w;
    let sb = cb.xy / cb.w;
    var d = (sb - sa) * pxPerNdc;      // in pixels
    let len = length(d);
    d = select(vec2<f32>(1.0, 0.0), d / max(len, 1e-9), len > 1e-6);
    let n = vec2<f32>(-d.y, d.x);
    let half = 0.5 * u.chunkRange.x;
    let along = select(-1.0, 1.0, e.x > 0.5);
    let offsetPx = n * (e.y * half) + d * (along * half);
    let offsetNdc = offsetPx * u.chunkRange.zw;
    let c = select(ca, cb, e.x > 0.5);
    var out : VertexOut;
    out.clip = vec4<f32>(c.xy + offsetNdc * c.w, c.z, c.w);
    out.colour = select(colourA, colourB, e.x > 0.5);
    let p = select(a, b, e.x > 0.5);
    out.viewPos = (u.view * vec4<f32>(p, 1.0)).xyz;
    return out;
}

@vertex
fn vs_wide(@builtin(vertex_index) vertexIndex : u32, inst : WideIn) -> VertexOut {
    // Each instance is its own four-vertex strip. Kept for the passes that
    // draw registry pipelines generically (depth-only, halo mask); the
    // forward pass pulls the rows instead (`vs_wide_pull`).
    return wide_corner(vertexIndex, inst.a, inst.colourA, inst.b, inst.colourB);
}

// ---- the pulled variant (PRD-128: the wide-line cost) ------------------------
//
// The same quads, drawn as one indexed triangle list whose vertices read their
// segment from the line buffer itself, bound as storage: the packed row is
// position (3 floats) and an unorm8x4 colour, 16 bytes, and a segment is two
// consecutive rows. Vertex `4 s + c` is corner `c` of segment `s`; a shared
// index buffer lists (0, 1, 2), (2, 1, 3) per segment, so each corner is
// shaded once and reused. The wide-line cost is vertex invocations (~2 ns
// each on an M1 Pro): the instanced four-vertex strip paid four per segment
// plus the instancing, a non-indexed list six. The other half of the cost is
// what each vertex hands the rasteriser -- a tiler stores it -- so the
// common case (no section plane on the object) passes the colour and the
// view depth the depth cue needs, not the view position (`vs_wide_pull`);
// an object under a section plane takes `vs_wide_pull_clip` and `fs_main`.

struct LineRow {
    position : vec3<f32>,
    rgba     : u32,
};

@group(1) @binding(0) var<storage, read> lineRows : array<LineRow>;

fn pulled_corner(vertexIndex : u32) -> VertexOut {
    let segment = vertexIndex >> 2u;
    let corner = vertexIndex & 3u;
    let ra = lineRows[2u * segment];
    let rb = lineRows[2u * segment + 1u];
    return wide_corner(corner, ra.position, unpack4x8unorm(ra.rgba),
                       rb.position, unpack4x8unorm(rb.rgba));
}

struct WideOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) colour     : vec4<f32>,
    @location(1) viewZ      : f32,
};

@vertex
fn vs_wide_pull(@builtin(vertex_index) vertexIndex : u32) -> WideOut {
    let full = pulled_corner(vertexIndex);
    var out : WideOut;
    out.clip = full.clip;
    out.colour = full.colour;
    out.viewZ = full.viewPos.z;
    return out;
}

@fragment
fn fs_wide(in: WideOut) -> @location(0) vec4<f32> {
    // `shade_unlit` reads only the view depth.
    return shade_unlit(in.colour, vec3<f32>(0.0, 0.0, in.viewZ));
}

@vertex
fn vs_wide_pull_clip(@builtin(vertex_index) vertexIndex : u32) -> VertexOut {
    return pulled_corner(vertexIndex);
}
