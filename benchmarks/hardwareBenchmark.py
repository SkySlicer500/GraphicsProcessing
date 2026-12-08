import math
import struct
import time

import numpy as np
import wgpu

WORKGROUP_SIZE = 256
COMPUTE_ITERS = 256
WARMUP_RUNS = 5
TIMED_RUNS = 20
TARGET_BUFFER_BYTES = 16 * 1024 * 1024

WGSL_SHADER = """
struct Params {
    n_elems: u32,
    iters: u32,
    row_stride: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read_write> wg_counter: atomic<u32>;

var<workgroup> shared_tile: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let idx: u32 = (global_id.y * params.row_stride + global_id.x) & (params.n_elems - 1u);
    let lid: u32 = local_id.x;

    // Primitive 1: Global VRAM read
    var val: f32 = src[idx];

    // Primitives 2-4: SIMT branch divergence, FP32 ALU (fma/max), and SFU (sin/inverseSqrt)
    for (var i: u32 = 0u; i < params.iters; i += 1u) {
        if ((lid & 1u) == 0u) {
            val = fma(val, 1.000005, 1e-5) + sin(val);
        } else {
            val = max(fma(val, 0.999995, 2e-5), 0.25) + inverseSqrt(abs(val) + 1.0);
        }
    }

    // Primitive 5: Workgroup shared memory + barrier synchronization + global VRAM write
    shared_tile[lid] = val;
    workgroupBarrier();
    dst[idx] = (val + shared_tile[lid ^ 1u]) * 0.5;

    // Primitive 6: Hardware atomic counter per workgroup
    if (lid == 0u) {
        atomicAdd(&wg_counter, 1u);
    }
}
"""


def get_limit(adapter, key: str, default: int):
    #Read a hardware limit across hyphenated or underscored wgpu limit keys.
    limits = adapter.limits
    return int(limits.get(key, limits.get(key.replace("-", "_"), default)))


def main():
    #Run a single unified compute benchmark exercising GPU primitives and limits.
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("No compatible GPU adapter found.")

    use_hw_timestamps = "timestamp-query" in adapter.features
    device = adapter.request_device_sync(
        required_features=["timestamp-query"] if use_hw_timestamps else []
    )

    max_binding = get_limit(adapter, "max-storage-buffer-binding-size", TARGET_BUFFER_BYTES)
    max_shared = get_limit(adapter, "max-compute-workgroup-storage-size", 0)
    max_wg_invocations = get_limit(adapter, "max-compute-invocations-per-workgroup", 0)
    max_wg_dim = get_limit(adapter, "max-compute-workgroups-per-dimension", 65535)

    target_bytes = min(TARGET_BUFFER_BYTES, max_binding)
    n_elems = 1 << int(math.log2(target_bytes // 4))
    buf_bytes = n_elems * 4

    total_wgs = max(1, n_elems // WORKGROUP_SIZE)
    wg_x = min(total_wgs, min(1024, max_wg_dim))
    wg_y = total_wgs // wg_x
    if wg_y > max_wg_dim:
        raise RuntimeError(
            f"Dispatch Y dimension ({wg_y}) exceeds device limit ({max_wg_dim})."
        )

    usage = wgpu.BufferUsage
    params_data = struct.pack("4I", n_elems, COMPUTE_ITERS, wg_x * WORKGROUP_SIZE, 0)
    params_buf = device.create_buffer_with_data(data=params_data, usage=usage.UNIFORM)
    in_data = np.linspace(0.5, 1.5, n_elems, dtype=np.float32)
    in_buf = device.create_buffer_with_data(data=in_data, usage=usage.STORAGE)
    out_buf = device.create_buffer(size=buf_bytes, usage=usage.STORAGE | usage.COPY_SRC)
    cnt_buf = device.create_buffer(
        size=4,
        usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST,
    )

    query_set = None
    ts_resolve_buf = None
    if use_hw_timestamps:
        query_set = device.create_query_set(type="timestamp", count=2)
        ts_resolve_buf = device.create_buffer(
            size=16,
            usage=usage.QUERY_RESOLVE | usage.COPY_SRC,
        )

    shader = device.create_shader_module(code=WGSL_SHADER)
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": shader, "entry_point": "main"},
    )
    bind_group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": params_buf, "offset": 0, "size": 16}},
            {"binding": 1, "resource": {"buffer": in_buf, "offset": 0, "size": buf_bytes}},
            {"binding": 2, "resource": {"buffer": out_buf, "offset": 0, "size": buf_bytes}},
            {"binding": 3, "resource": {"buffer": cnt_buf, "offset": 0, "size": 4}},
        ],
    )

    pass_kwargs = {}
    if use_hw_timestamps:
        pass_kwargs["timestamp_writes"] = {
            "query_set": query_set,
            "beginning_of_pass_write_index": 0,
            "end_of_pass_write_index": 1,
        }

    samples_ms = []
    for run_idx in range(WARMUP_RUNS + TIMED_RUNS):
        device.queue.write_buffer(cnt_buf, 0, b"\x00\x00\x00\x00")

        encoder = device.create_command_encoder()
        cpass = encoder.begin_compute_pass(**pass_kwargs)
        cpass.set_pipeline(pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups(wg_x, wg_y, 1)
        cpass.end()

        if use_hw_timestamps:
            encoder.resolve_query_set(query_set, 0, 2, ts_resolve_buf, 0)

        t0 = time.perf_counter_ns()
        device.queue.submit([encoder.finish()])

        if use_hw_timestamps:
            raw_ts = device.queue.read_buffer(ts_resolve_buf)
            ts = np.frombuffer(raw_ts, dtype=np.uint64)
            dt_ns = int(ts[1]) - int(ts[0])
            if dt_ns <= 0:
                dt_ns = time.perf_counter_ns() - t0
        else:
            _ = device.queue.read_buffer(out_buf, 0, 4)
            dt_ns = time.perf_counter_ns() - t0

        if run_idx >= WARMUP_RUNS:
            samples_ms.append(dt_ns / 1e6)

    arr = np.array(samples_ms, dtype=np.float64)
    med_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))

    atomic_count = struct.unpack("I", device.queue.read_buffer(cnt_buf))[0]
    sample_out = np.frombuffer(device.queue.read_buffer(out_buf, 0, 64), dtype=np.float32)
    is_finite = bool(np.isfinite(sample_out).all())

    gops = (n_elems * COMPUTE_ITERS * 4) / (med_ms * 1e6)
    gb_s = (buf_bytes * 2) / (med_ms * 1e6)

    timer_mode = (
        "GPU Hardware Timestamps" if use_hw_timestamps else "Synchronized CPU Fallback"
    )
    print("GPU Adapter :", getattr(adapter, "summary", adapter.info))
    print("Timer Mode  :", timer_mode)
    print(
        "GPU Limits  : Storage=", max_binding >> 20, "MiB |",
        "Shared=", max_shared >> 10, "KiB |",
        "MaxWG=", max_wg_invocations, "|",
        "MaxGridDim=", max_wg_dim,
    )
    print(
        "Unified Pass:", round(med_ms, 3), "ms median |",
        round(p95_ms, 3), "ms p95 |",
        round(gops, 2), "GOp/s |",
        round(gb_s, 1), "GB/s",
    )
    print("Verification: Atomics=", atomic_count, "/", wg_x * wg_y, "| Finite=", is_finite)

main()