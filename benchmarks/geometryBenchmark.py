import math
from pathlib import Path
import struct
import time

import matplotlib.image as mpimg
import numpy as np
import wgpu

WIDTH = 512
HEIGHT = 512
NUM_CUBES = 1024
TRIANGLES_PER_CUBE = 12
WARMUP_RUNS = 5
TIMED_RUNS = 20

WGSL_SHADER = """
struct SceneUniforms {
    mvp: mat4x4<f32>,
    grid_side: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec3<f32>,
    @builtin(instance_index) inst_id: u32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let side = scene.grid_side;
    let ix = f32(v.inst_id % side) - f32(side - 1u) * 0.5;
    let iy = f32((v.inst_id / side) % side) - f32(side - 1u) * 0.5;
    let iz = f32(v.inst_id / (side * side)) - 1.5;

    let angle = f32(v.inst_id) * 0.23;
    let c = cos(angle);
    let s = sin(angle);
    let p = v.pos * 0.55;
    let rot_p = vec3<f32>(
        p.x * c - p.z * s,
        p.y,
        p.x * s + p.z * c,
    );
    let world_pos = rot_p + vec3<f32>(ix * 1.15, iy * 1.15, iz * 1.4);

    var out: VertexOut;
    out.clip_pos = scene.mvp * vec4<f32>(world_pos, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"""


# Build a combined WebGPU (depth 0..1) perspective-view matrix in column-major order.
def build_perspective_view_matrix(aspect: float) -> np.ndarray:
    fov_y = math.radians(55.0)
    near = 0.5
    far = 80.0
    f = 1.0 / math.tan(fov_y / 2.0)

    proj = np.array(
        [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), (near * far) / (near - far)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    view = np.eye(4, dtype=np.float32)
    view[2, 3] = -18.0
    mvp = proj @ view
    return np.ascontiguousarray(mvp.T, dtype=np.float32)


# Create indexed 3D cube vertices (pos + RGB) and CCW triangle indices.
def build_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [
            [-0.5, -0.5, -0.5, 0.15, 0.25, 0.85],
            [0.5, -0.5, -0.5, 0.85, 0.25, 0.25],
            [0.5, 0.5, -0.5, 0.95, 0.75, 0.20],
            [-0.5, 0.5, -0.5, 0.20, 0.85, 0.45],
            [-0.5, -0.5, 0.5, 0.25, 0.65, 0.95],
            [0.5, -0.5, 0.5, 0.95, 0.35, 0.65],
            [0.5, 0.5, 0.5, 0.98, 0.92, 0.35],
            [-0.5, 0.5, 0.5, 0.35, 0.95, 0.85],
        ],
        dtype=np.float32,
    )
    indices = np.array(
        [
            4, 5, 6, 4, 6, 7,  # Front (+Z)
            1, 0, 3, 1, 3, 2,  # Back (-Z)
            5, 1, 2, 5, 2, 6,  # Right (+X)
            0, 4, 7, 0, 7, 3,  # Left (-X)
            7, 6, 2, 7, 2, 3,  # Top (+Y)
            0, 1, 5, 0, 5, 4,  # Bottom (-Y)
        ],
        dtype=np.uint16,
    )
    return vertices, indices


# Render 3D triangle-mesh cubes offscreen with depth testing and measure throughput.
def main():
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("No compatible GPU adapter found.")

    use_hw_ts = "timestamp-query" in adapter.features
    device = adapter.request_device_sync(
        required_features=["timestamp-query"] if use_hw_ts else []
    )

    vertices, indices = build_cube_mesh()
    grid_side = 16
    mvp_bytes = build_perspective_view_matrix(WIDTH / HEIGHT).tobytes()
    uniform_bytes = mvp_bytes + struct.pack("4I", grid_side, 0, 0, 0)

    usage = wgpu.BufferUsage
    vbo = device.create_buffer_with_data(data=vertices, usage=usage.VERTEX)
    ibo = device.create_buffer_with_data(data=indices, usage=usage.INDEX)
    ubo = device.create_buffer_with_data(data=uniform_bytes, usage=usage.UNIFORM)

    color_tex = device.create_texture(
        size=(WIDTH, HEIGHT, 1),
        format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    depth_tex = device.create_texture(
        size=(WIDTH, HEIGHT, 1),
        format="depth32float",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
    )
    color_view = color_tex.create_view()
    depth_view = depth_tex.create_view()

    readback_buf = device.create_buffer(
        size=WIDTH * HEIGHT * 4,
        usage=usage.COPY_DST | usage.COPY_SRC,
    )

    shader = device.create_shader_module(code=WGSL_SHADER)
    pipeline = device.create_render_pipeline(
        layout="auto",
        vertex={
            "module": shader,
            "entry_point": "vs_main",
            "buffers": [
                {
                    "array_stride": 24,
                    "step_mode": "vertex",
                    "attributes": [
                        {"format": "float32x3", "offset": 0, "shader_location": 0},
                        {"format": "float32x3", "offset": 12, "shader_location": 1},
                    ],
                }
            ],
        },
        fragment={
            "module": shader,
            "entry_point": "fs_main",
            "targets": [{"format": "rgba8unorm"}],
        },
        primitive={
            "topology": "triangle-list",
            "cull_mode": "back",
            "front_face": "ccw",
        },
        depth_stencil={
            "format": "depth32float",
            "depth_write_enabled": True,
            "depth_compare": "less",
        },
    )

    bind_group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[{"binding": 0, "resource": {"buffer": ubo, "offset": 0, "size": 80}}],
    )

    query_set = None
    ts_resolve_buf = None
    rpass_ts = {}
    if use_hw_ts:
        query_set = device.create_query_set(type="timestamp", count=2)
        ts_resolve_buf = device.create_buffer(
            size=16,
            usage=usage.QUERY_RESOLVE | usage.COPY_SRC,
        )
        rpass_ts["timestamp_writes"] = {
            "query_set": query_set,
            "beginning_of_pass_write_index": 0,
            "end_of_pass_write_index": 1,
        }

    samples_ms = []
    for run_idx in range(WARMUP_RUNS + TIMED_RUNS):
        encoder = device.create_command_encoder()
        rpass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": color_view,
                    "clear_value": (0.04, 0.05, 0.08, 1.0),
                    "load_op": "clear",
                    "store_op": "store",
                }
            ],
            depth_stencil_attachment={
                "view": depth_view,
                "depth_clear_value": 1.0,
                "depth_load_op": "clear",
                "depth_store_op": "store",
            },
            **rpass_ts,
        )
        rpass.set_pipeline(pipeline)
        rpass.set_bind_group(0, bind_group)
        rpass.set_vertex_buffer(0, vbo)
        rpass.set_index_buffer(ibo, "uint16")
        rpass.draw_indexed(len(indices), NUM_CUBES, 0, 0, 0)
        rpass.end()

        if use_hw_ts:
            encoder.resolve_query_set(query_set, 0, 2, ts_resolve_buf, 0)
        else:
            encoder.copy_texture_to_buffer(
                {"texture": color_tex, "mip_level": 0, "origin": (0, 0, 0)},
                {"buffer": readback_buf, "offset": 0, "bytes_per_row": WIDTH * 4, "rows_per_image": HEIGHT},
                (WIDTH, HEIGHT, 1),
            )

        t0 = time.perf_counter_ns()
        device.queue.submit([encoder.finish()])

        if use_hw_ts:
            ts = np.frombuffer(device.queue.read_buffer(ts_resolve_buf), dtype=np.uint64)
            dt_ns = int(ts[1]) - int(ts[0])
            if dt_ns <= 0:
                dt_ns = time.perf_counter_ns() - t0
        else:
            _ = device.queue.read_buffer(readback_buf, 0, 4)
            dt_ns = time.perf_counter_ns() - t0

        if run_idx >= WARMUP_RUNS:
            samples_ms.append(dt_ns / 1e6)

    # Copy final frame to readback buffer and verify 3D triangles were rasterized
    verify_enc = device.create_command_encoder()
    verify_enc.copy_texture_to_buffer(
        {"texture": color_tex, "mip_level": 0, "origin": (0, 0, 0)},
        {"buffer": readback_buf, "offset": 0, "bytes_per_row": WIDTH * 4, "rows_per_image": HEIGHT},
        (WIDTH, HEIGHT, 1),
    )
    device.queue.submit([verify_enc.finish()])
    pixels = np.frombuffer(device.queue.read_buffer(readback_buf), dtype=np.uint8).reshape(
        HEIGHT, WIDTH, 4
    )
    frame_path = Path(__file__).with_name("geometry_frame.png")
    mpimg.imsave(frame_path, pixels)

    bg_pixel = np.array([10, 13, 20, 255], dtype=np.uint8)
    drawn_pixels = int(np.any(np.abs(pixels.astype(np.int16) - bg_pixel) > 5, axis=2).sum())
    coverage_pct = (drawn_pixels / (WIDTH * HEIGHT)) * 100.0

    med_ms = float(np.median(samples_ms))
    total_tris = NUM_CUBES * TRIANGLES_PER_CUBE
    mtri_s = (total_tris / (med_ms / 1e3)) / 1e6

    print("GPU Adapter :", getattr(adapter, "summary", adapter.info))
    print("Timer Mode  :", "GPU Hardware Timestamps" if use_hw_ts else "Synchronized CPU Fallback")
    print("3D Geometry :", NUM_CUBES, "3D cubes (", total_tris, "triangles) @", WIDTH, "x", HEIGHT)
    print("Render Perf :", round(med_ms, 3), "ms median |", round(mtri_s, 2), "MTri/s")
    print("Rasterized  :", drawn_pixels, "pixels (", round(coverage_pct, 1), "% screen coverage)")
    print("Saved Frame :", frame_path)


main()
