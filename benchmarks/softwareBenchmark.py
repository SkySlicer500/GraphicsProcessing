import math
import struct
import time

import numpy as np
import wgpu

WORKGROUP_SIZE = 256
NUM_TRIS = 131072
MAT_DIM = 512
WARMUP_RUNS = 5
TIMED_RUNS = 20

WGSL_TRIANGLE_SHADER = """
struct GeomParams {
    mvp: mat4x4<f32>,
    n_tris: u32,
    row_stride: u32,
    min_ndc_area: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: GeomParams;
@group(0) @binding(1) var<storage, read> tris: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_status: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.y * params.row_stride + global_id.x;
    if (idx >= params.n_tris) {
        return;
    }

    let base = idx * 3u;
    let c0 = params.mvp * vec4<f32>(tris[base].xyz, 1.0);
    let c1 = params.mvp * vec4<f32>(tris[base + 1u].xyz, 1.0);
    let c2 = params.mvp * vec4<f32>(tris[base + 2u].xyz, 1.0);

    let p0 = c0.xy / max(abs(c0.w), 1e-4);
    let p1 = c1.xy / max(abs(c1.w), 1e-4);
    let p2 = c2.xy / max(abs(c2.w), 1e-4);

    // Signed 2D screen area in NDC (CCW front-facing > 0, back-facing <= 0)
    let signed_area = 0.5 * ((p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y));
    let in_front = (c0.w > 0.0) && (c1.w > 0.0) && (c2.w > 0.0);
    let in_bounds = (
        max(max(p0.x, p1.x), p2.x) >= -1.0 && min(min(p0.x, p1.x), p2.x) <= 1.0 &&
        max(max(p0.y, p1.y), p2.y) >= -1.0 && min(min(p0.y, p1.y), p2.y) <= 1.0
    );

    let front_facing = f32(in_front && signed_area > 0.0);
    let subpixel = f32(in_front && signed_area > 0.0 && signed_area < params.min_ndc_area);
    let visible = f32(in_front && in_bounds && signed_area >= params.min_ndc_area);

    out_status[idx] = vec4<f32>(
        select(0.0, signed_area, visible > 0.5),
        front_facing,
        subpixel,
        visible,
    );
}
"""

WGSL_MATMUL_SHADER = """
struct MatParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: MatParams;
@group(0) @binding(1) var<storage, read> mat_a: array<f32>;
@group(0) @binding(2) var<storage, read> mat_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> mat_c: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let col = global_id.x;
    let row = global_id.y;
    if (row >= params.m || col >= params.n) {
        return;
    }

    var acc: f32 = 0.0;
    let a_row = row * params.k;
    for (var i: u32 = 0u; i < params.k; i += 1u) {
        acc = fma(mat_a[a_row + i], mat_b[i * params.n + col], acc);
    }
    mat_c[row * params.n + col] = acc;
}
"""


# Build a column-major 3D perspective-view matrix (WebGPU depth 0..1).
def build_mvp_matrix() -> np.ndarray:
    f = 1.0 / math.tan(math.radians(55.0) / 2.0)
    near = 0.5
    far = 50.0
    proj = np.array(
        [
            [f, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), (near * far) / (near - far)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    view = np.eye(4, dtype=np.float32)
    view[2, 3] = -5.0
    return np.ascontiguousarray((proj @ view).T, dtype=np.float32)


# Time a compute pipeline across warmup and timed passes using HW timestamps or CPU sync.
def time_compute_pass(
    device,
    pipeline,
    bind_group,
    wg_x: int,
    wg_y: int,
    sync_buf,
    use_hw_ts: bool,
    query_set,
    ts_resolve_buf,
) -> tuple[float, float]:
    pass_kwargs = {}
    if use_hw_ts:
        pass_kwargs["timestamp_writes"] = {
            "query_set": query_set,
            "beginning_of_pass_write_index": 0,
            "end_of_pass_write_index": 1,
        }

    samples_ms = []
    for run_idx in range(WARMUP_RUNS + TIMED_RUNS):
        encoder = device.create_command_encoder()
        cpass = encoder.begin_compute_pass(**pass_kwargs)
        cpass.set_pipeline(pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups(wg_x, wg_y, 1)
        cpass.end()

        if use_hw_ts:
            encoder.resolve_query_set(query_set, 0, 2, ts_resolve_buf, 0)

        t0 = time.perf_counter_ns()
        device.queue.submit([encoder.finish()])

        if use_hw_ts:
            ts = np.frombuffer(device.queue.read_buffer(ts_resolve_buf), dtype=np.uint64)
            dt_ns = int(ts[1]) - int(ts[0])
            if dt_ns <= 0:
                dt_ns = time.perf_counter_ns() - t0
        else:
            _ = device.queue.read_buffer(sync_buf, 0, 4)
            dt_ns = time.perf_counter_ns() - t0

        if run_idx >= WARMUP_RUNS:
            samples_ms.append(dt_ns / 1e6)

    arr = np.array(samples_ms, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95))


# Test 1 (3D Geometry bridge): evaluate triangle culling, sub-pixel waste, and survival efficiency.
def benchmark_triangle_efficiency(device, use_hw_ts: bool, query_set, ts_resolve_buf):
    rng = np.random.default_rng(0)
    centers = rng.uniform(-3.0, 3.0, size=(NUM_TRIS, 1, 3)).astype(np.float32)
    scales = rng.uniform(0.01, 0.35, size=(NUM_TRIS, 1, 1)).astype(np.float32)
    offsets = rng.normal(0.0, 1.0, size=(NUM_TRIS, 3, 3)).astype(np.float32) * scales
    verts_xyz = centers + offsets
    tris_v4 = np.zeros((NUM_TRIS, 3, 4), dtype=np.float32)
    tris_v4[:, :, :3] = verts_xyz
    tris_v4[:, :, 3] = 1.0

    # Threshold equivalent to a 1-pixel triangle on a 512x512 NDC viewport
    min_ndc_area = 4.0 / (512.0 * 512.0)
    total_wgs = math.ceil(NUM_TRIS / WORKGROUP_SIZE)
    wg_x = min(total_wgs, 1024)
    wg_y = math.ceil(total_wgs / wg_x)

    mvp_bytes = build_mvp_matrix().tobytes()
    meta_bytes = struct.pack("2IfI", NUM_TRIS, wg_x * WORKGROUP_SIZE, min_ndc_area, 0)

    usage = wgpu.BufferUsage
    params_buf = device.create_buffer_with_data(data=mvp_bytes + meta_bytes, usage=usage.UNIFORM)
    in_buf = device.create_buffer_with_data(data=tris_v4, usage=usage.STORAGE)
    out_bytes = NUM_TRIS * 16
    out_buf = device.create_buffer(size=out_bytes, usage=usage.STORAGE | usage.COPY_SRC)

    shader = device.create_shader_module(code=WGSL_TRIANGLE_SHADER)
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": shader, "entry_point": "main"},
    )
    bind_group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": params_buf, "offset": 0, "size": 80}},
            {"binding": 1, "resource": {"buffer": in_buf, "offset": 0, "size": tris_v4.nbytes}},
            {"binding": 2, "resource": {"buffer": out_buf, "offset": 0, "size": out_bytes}},
        ],
    )

    med_ms, p95_ms = time_compute_pass(
        device, pipeline, bind_group, wg_x, wg_y, out_buf, use_hw_ts, query_set, ts_resolve_buf
    )

    status = np.frombuffer(device.queue.read_buffer(out_buf), dtype=np.float32).reshape(NUM_TRIS, 4)
    front_cnt = int(status[:, 1].sum())
    subpix_cnt = int(status[:, 2].sum())
    visible_cnt = int(status[:, 3].sum())
    culled_cnt = NUM_TRIS - front_cnt
    eff_pct = (visible_cnt / NUM_TRIS) * 100.0
    mtri_s = (NUM_TRIS / (med_ms / 1e3)) / 1e6

    print("Triangle Efficiency               :", NUM_TRIS, "tris |", round(med_ms, 3), "ms median |", round(p95_ms, 3), "ms p95 |", round(mtri_s, 2), "MTri/s")
    print("  Efficiency Breakdown            :", visible_cnt, "visible (", round(eff_pct, 1), "% eff) |", culled_cnt, "back-culled |", subpix_cnt, "sub-pixel")


# Test 2 (AI bridge): run dense matrix multiplication C = A @ B and verify against NumPy.
def benchmark_matrix_multiply(device, use_hw_ts: bool, query_set, ts_resolve_buf):
    rng = np.random.default_rng(1)
    mat_a = rng.uniform(-1.0, 1.0, size=(MAT_DIM, MAT_DIM)).astype(np.float32)
    mat_b = rng.uniform(-1.0, 1.0, size=(MAT_DIM, MAT_DIM)).astype(np.float32)
    c_bytes = MAT_DIM * MAT_DIM * 4

    usage = wgpu.BufferUsage
    params_buf = device.create_buffer_with_data(
        data=struct.pack("4I", MAT_DIM, MAT_DIM, MAT_DIM, 0),
        usage=usage.UNIFORM,
    )
    a_buf = device.create_buffer_with_data(data=mat_a, usage=usage.STORAGE)
    b_buf = device.create_buffer_with_data(data=mat_b, usage=usage.STORAGE)
    c_buf = device.create_buffer(size=c_bytes, usage=usage.STORAGE | usage.COPY_SRC)

    shader = device.create_shader_module(code=WGSL_MATMUL_SHADER)
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": shader, "entry_point": "main"},
    )
    bind_group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": params_buf, "offset": 0, "size": 16}},
            {"binding": 1, "resource": {"buffer": a_buf, "offset": 0, "size": mat_a.nbytes}},
            {"binding": 2, "resource": {"buffer": b_buf, "offset": 0, "size": mat_b.nbytes}},
            {"binding": 3, "resource": {"buffer": c_buf, "offset": 0, "size": c_bytes}},
        ],
    )

    wg_x = math.ceil(MAT_DIM / 16)
    wg_y = math.ceil(MAT_DIM / 16)
    med_ms, p95_ms = time_compute_pass(
        device, pipeline, bind_group, wg_x, wg_y, c_buf, use_hw_ts, query_set, ts_resolve_buf
    )

    c_gpu = np.frombuffer(device.queue.read_buffer(c_buf), dtype=np.float32).reshape(MAT_DIM, MAT_DIM)
    c_ref = mat_a @ mat_b
    max_diff = float(np.max(np.abs(c_gpu - c_ref)))
    flops = 2 * MAT_DIM * MAT_DIM * MAT_DIM
    gflops = (flops / (med_ms / 1e3)) / 1e9

    print("Matrix Multiplication             :", MAT_DIM, "x", MAT_DIM, "@", MAT_DIM, "x", MAT_DIM, "|", round(med_ms, 3), "ms median |", round(p95_ms, 3), "ms p95 |", round(gflops, 2), "GFLOP/s")
    print("  Verification                    : Max |Diff|=", round(max_diff, 6), "| Match (atol=1e-3)=", bool(np.allclose(c_gpu, c_ref, atol=1e-3)))


# Run the 3D triangle efficiency and AI matrix multiplication software benchmarks.
def main():
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("No compatible GPU adapter found.")

    use_hw_ts = "timestamp-query" in adapter.features
    device = adapter.request_device_sync(
        required_features=["timestamp-query"] if use_hw_ts else []
    )

    query_set = None
    ts_resolve_buf = None
    if use_hw_ts:
        query_set = device.create_query_set(type="timestamp", count=2)
        ts_resolve_buf = device.create_buffer(
            size=16,
            usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC,
        )

    print("GPU Adapter :", getattr(adapter, "summary", adapter.info))
    print("Timer Mode  :", "GPU Hardware Timestamps" if use_hw_ts else "Synchronized CPU Fallback")
    benchmark_triangle_efficiency(device, use_hw_ts, query_set, ts_resolve_buf)
    benchmark_matrix_multiply(device, use_hw_ts, query_set, ts_resolve_buf)

main()