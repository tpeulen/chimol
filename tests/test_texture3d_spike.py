"""3-D textures in wgpu on this machine: the volume path's load-bearing bet.

Slices and raymarch both sample a ``texture_3d``; WebGPU has them, but the
format and filtering details are adapter territory. This spike pins, before
anything is built on it, that a 64³ ``r16float`` texture -- the brick format,
half the bytes of ``r32float`` and filterable in core WebGPU -- uploads and
samples back the values written into it, through a real render pass.
"""
from __future__ import annotations

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")


@pytest.fixture()
def device():
    import wgpu.backends.auto  # noqa: F401 -- select the backend

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        pytest.skip("no WebGPU adapter")
    return adapter.request_device_sync()


SHADER = """
@group(0) @binding(0) var brick : texture_3d<f32>;
@group(0) @binding(1) var tex : sampler;

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let c = p[vi];
    return vec4<f32>(c, 0.0, 1.0);
}

// Sample the brick at this pixel: ``position`` is already the pixel centre,
// so uvw covers the texture exactly, and v runs bottom-up against the image.
@fragment
fn fs_main(@builtin(position) frag : vec4<f32>) -> @location(0) vec4<f32> {
    let n = 64.0;
    let uvw = vec3<f32>(frag.x / n, 1.0 - frag.y / n, 0.5);
    let s = textureSample(brick, tex, uvw).r;
    return vec4<f32>(clamp(s, 0.0, 1.0), 0.0, 0.0, 1.0);
}
"""


def test_r16float_texture_3d_samples_back(device):
    """A 3-D half-float brick samples, filtered, what was written into it."""
    n = 64
    rng = np.random.default_rng(11)
    values = rng.uniform(0.0, 1.0, size=(n, n, n)).astype(np.float16)

    texture = device.create_texture(
        size=(n, n, n), dimension="3d", format="r16float",
        usage=wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.TEXTURE_BINDING,
    )
    # Texture axes are (x, y, z) of the *file* layout: the writer transposes
    # numpy's (x, y, z) into (z, y, x) row-major upload -- the volume code
    # does the same, and this is the convention it must keep.
    device.queue.write_texture(
        {"texture": texture, "origin": (0, 0, 0), "mip_level": 0},
        np.ascontiguousarray(values.transpose(2, 1, 0)).tobytes(),
        {"bytes_per_row": n * 2, "rows_per_image": n},
        (n, n, n),
    )

    target = device.create_texture(
        size=(n, n), format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    module = device.create_shader_module(code=SHADER)
    layout = device.create_bind_group_layout(entries=[
        {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
         "texture": {"sample_type": "float", "view_dimension": "3d"}},
        {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
         "sampler": {"type": "filtering"}},
    ])
    group = device.create_bind_group(layout=layout, entries=[
        {"binding": 0, "resource": texture.create_view(dimension="3d")},
        {"binding": 1, "resource": device.create_sampler(
            mag_filter="linear", min_filter="linear")},
    ])
    pipeline = device.create_render_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[layout]),
        vertex={"module": module, "entry_point": "vs_main", "buffers": []},
        fragment={"module": module, "entry_point": "fs_main",
                  "targets": [{"format": "rgba8unorm"}]},
        primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
    )
    encoder = device.create_command_encoder()
    rp = encoder.begin_render_pass(color_attachments=[{
        "view": target.create_view(), "load_op": wgpu.LoadOp.clear,
        "store_op": wgpu.StoreOp.store, "clear_value": (0, 0, 0, 1)}])
    rp.set_pipeline(pipeline)
    rp.set_bind_group(0, group)
    rp.draw(6, 1, 0, 0)
    rp.end()
    stage = device.create_buffer(
        size=n * n * 4, usage=wgpu.BufferUsage.COPY_DST
        | wgpu.BufferUsage.MAP_READ)
    encoder.copy_texture_to_buffer(
        {"texture": target, "origin": (0, 0, 0), "mip_level": 0},
        {"buffer": stage, "offset": 0,
         "bytes_per_row": n * 4, "rows_per_image": n},
        (n, n, 1))
    device.queue.submit([encoder.finish()])
    stage.map_sync("read")
    got = np.frombuffer(stage.read_mapped(), dtype=np.uint8).reshape(n, n, 4)
    stage.unmap()

    # Slice z = 31.5 (the shader's uvw.z = 0.5) averages voxels 31 and 32;
    # 8-bit output quantises to 1/255. The screen orientation relative to
    # numpy's array order is the *pipeline's* bookkeeping, pinned by the
    # volume tests against the container's own meta -- the spike only has to
    # prove the values come back, so accept either y orientation.
    want = (values[:, :, 31:33].astype(np.float32).mean(axis=2))
    got_f = got[:, :, 0].astype(np.float32) / 255.0
    error = min(np.abs(got_f - want).max(), np.abs(got_f - want.T).max(),
                np.abs(got_f[::-1] - want).max(),
                np.abs(got_f[::-1] - want.T).max())
    assert error < 0.02, (error, got_f[:2, :2], want[:2, :2])


def test_adapter_reports_3d_limits(device):
    """The brick plan needs 64³ textures and 8-bit LUTs -- both core."""
    limits = device.limits
    assert limits["max-texture-dimension-3d"] >= 256, limits[
        "max-texture-dimension-3d"]
