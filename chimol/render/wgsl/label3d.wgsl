// 3-D labels, depth-tested against the scene (PRD-128 WP10, `label_occlusion`).
//
// Not a shader of its own: appended to emtk's `ui.wgsl` (which `load_wgsl`
// already prefixes with the shading prelude), so the labels are drawn by the
// chrome's own fragment stage from the chrome's own glyph atlas. This file
// adds only a vertex stage that places each glyph quad at its anchor's depth
// instead of at zero, so the pass's depth test hides a label whose atom is
// behind something else. `render/figure.py` builds the quads; the anchor is
// nudged towards the eye first, so a label on the front of its own atom is
// not hidden by that atom.

@vertex
fn vs_label3d(
    @location(0) position : vec2<f32>,
    @location(1) uv       : vec2<f32>,
    @location(2) colour   : vec4<f32>,
    @location(3) box      : vec4<f32>,
    @location(4) depth    : f32,
) -> UiOut {
    // `vs_ui`'s placement (an entry point cannot call another), at depth.
    var out : UiOut;
    let ndc = vec2<f32>(
         position.x / ui.viewport.x * 2.0 - 1.0,
         1.0 - position.y / ui.viewport.y * 2.0,
    );
    out.clip = vec4<f32>(ndc, clamp(depth, 0.0, 1.0), 1.0);
    out.uv = uv;
    out.colour = colour;
    out.box = box;
    out.pixel = position;
    return out;
}
