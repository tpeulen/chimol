// The SMLM field's own maximum, reduced to a 1x1 texture on the GPU.
//
// A localization cloud's density range depends on the camera: zoom in and
// every texel holds dozens of emitters; pull back and the same data is a
// thin haze. A *fixed* saturation scale therefore saturates somewhere --
// measured on the shipped pore, p50 == p90 == p99 of luminance: a flat
// orange sheet. Normalising against the field's own brightest texel gives
// the picture its full dynamic range at every distance, and reducing on the
// GPU costs no readback and no sync: the resolve simply samples this 1x1
// texture beside the field.
//
// A 64x64 grid of max() taps -- four thousand reads, one fragment. The
// bright structures in a localization image (pore cores, clusters) are far
// wider than 1/64 of the frame, so the grid's max is the field's max for
// every picture this is for.

@group(0) @binding(0) var fieldTexture : texture_2d<f32>;
@group(0) @binding(1) var fieldSampler : sampler;

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex : u32) -> @builtin(position) vec4<f32> {
    // One triangle over the single texel.
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0),
    );
    let c = p[vertexIndex];
    return vec4<f32>(c, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag : vec4<f32>) -> @location(0) f32 {
    let size = vec2<f32>(textureDimensions(fieldTexture));
    var top = 0.0;
    for (var j = 0u; j < 64u; j = j + 1u) {
        for (var i = 0u; i < 64u; i = 1u + i) {
            let uv = (vec2<f32>(f32(i), f32(j)) + 0.5) / 64.0;
            let density = textureSampleLevel(fieldTexture, fieldSampler, uv, 0.0).a;
            top = max(top, density);
        }
    }
    return top;
}
