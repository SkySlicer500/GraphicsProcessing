import struct
import time

import numpy as np
import wgpu

WG_SIZE = 256
NUM_WGS = 1024
TOTAL_THREADS = WG_SIZE * NUM_WGS
WORK_ITERS = 64
WARMUP_RUNS = 5
TIMED_RUNS = 20

WGSL_SHADER = """
struct Params {
    mode: u32,
    work_iters: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> racy_counter: array<u32>;
@group(0) @binding(2) var<storage, read_write> atomic_counter: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sink: array<f32>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let gid = global_id.x;
    let lid = local_id.x;

    // Simulate real per-thread GPU compute work before updating the shared counter
    var acc: f32 = f32(gid & 255u) * 0.001 + 1.0;
    for (var i: u32 = 0u; i < params.work_iters; i += 1u) {
        acc = fma(acc, 1.0001, 0.0001);
    }
    sink[gid] = acc;

    // Evaluates to 1u at runtime while remaining data-dependent on the compute loop
    let inc: u32 = select(0u, 1u, acc > 0.0);

    if (params.mode == 0u) {
        // Intentional data race: unsynchronized read-modify-write across 262,144 threads
        racy_counter[0] = racy_counter[0] + inc;
    } else if (params.mode == 1u) {
        // Race-free but high contention: every thread serializes on 1 global atomic
        atomicAdd(&atomic_counter[0], inc);
    } else {
        // Optimized race-free: reduce in fast workgroup memory, 1 atomic per workgroup
        smem[lid] = inc;
        workgroupBarrier();
        for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                smem[lid] += smem[lid + stride];
            }
            workgroupBarrier();
        }
        if (lid == 0u) {
            atomicAdd(&atomic_counter[0], smem[0]);
        }
    }
}
"""


# Demonstrate a GPU race condition, lost-update waste, and atomic contention waste.
def main():
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("No compatible GPU adapter found.")

    use_hw_ts = "timestamp-query" in adapter.features
    device = adapter.request_device_sync(
        required_features=["timestamp-query"] if use_hw_ts else []
    )

    usage = wgpu.BufferUsage
    params_buf = device.create_buffer(size=16, usage=usage.UNIFORM | usage.COPY_DST)
    racy_buf = device.create_buffer(
        size=4,
        usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST,
    )
    atomic_buf = device.create_buffer(
        size=4,
        usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST,
    )
    sink_buf = device.create_buffer(
        size=TOTAL_THREADS * 4,
        usage=usage.STORAGE | usage.COPY_SRC,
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
            {"binding": 1, "resource": {"buffer": racy_buf, "offset": 0, "size": 4}},
            {"binding": 2, "resource": {"buffer": atomic_buf, "offset": 0, "size": 4}},
            {"binding": 3, "resource": {"buffer": sink_buf, "offset": 0, "size": TOTAL_THREADS * 4}},
        ],
    )

    query_set = None
    ts_resolve_buf = None
    pass_kwargs = {}
    if use_hw_ts:
        query_set = device.create_query_set(type="timestamp", count=2)
        ts_resolve_buf = device.create_buffer(
            size=16,
            usage=usage.QUERY_RESOLVE | usage.COPY_SRC,
        )
        pass_kwargs["timestamp_writes"] = {
            "query_set": query_set,
            "beginning_of_pass_write_index": 0,
            "end_of_pass_write_index": 1,
        }

    def run_mode(mode: int) -> tuple[float, int]:
        device.queue.write_buffer(params_buf, 0, struct.pack("4I", mode, WORK_ITERS, 0, 0))
        samples_ms = []
        for run_idx in range(WARMUP_RUNS + TIMED_RUNS):
            device.queue.write_buffer(racy_buf, 0, b"\x00\x00\x00\x00")
            device.queue.write_buffer(atomic_buf, 0, b"\x00\x00\x00\x00")

            encoder = device.create_command_encoder()
            cpass = encoder.begin_compute_pass(**pass_kwargs)
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(NUM_WGS, 1, 1)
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
                _ = device.queue.read_buffer(sink_buf, 0, 4)
                dt_ns = time.perf_counter_ns() - t0

            if run_idx >= WARMUP_RUNS:
                samples_ms.append(dt_ns / 1e6)

        target_buf = racy_buf if mode == 0 else atomic_buf
        observed = struct.unpack("I", device.queue.read_buffer(target_buf))[0]
        return float(np.median(samples_ms)), observed

    racy_ms, racy_count = run_mode(0)
    naive_ms, naive_count = run_mode(1)
    opt_ms, opt_count = run_mode(2)

    lost_updates = TOTAL_THREADS - racy_count
    wasted_work_pct = (lost_updates / TOTAL_THREADS) * 100.0
    contention_slowdown = naive_ms / opt_ms
    wasted_time_ms = max(0.0, naive_ms - opt_ms)

    print("GPU Adapter       :", getattr(adapter, "summary", adapter.info))
    print("Timer Mode        :", "GPU Hardware Timestamps" if use_hw_ts else "Synchronized CPU Fallback")
    print("Expected Updates  :", TOTAL_THREADS, "(", NUM_WGS, "workgroups x", WG_SIZE, "threads )\n")
    print("1. Race Condition :", racy_count, "/", TOTAL_THREADS, "recorded |", round(racy_ms, 3), "ms")
    print("   Lost / Wasted  :", lost_updates, "updates dropped (", round(wasted_work_pct, 2), "% of GPU work wasted)")
    print("2. Global Atomic  :", naive_count, "/", TOTAL_THREADS, "recorded |", round(naive_ms, 3), "ms")
    print("3. Shared-Reduced :", opt_count, "/", TOTAL_THREADS, "recorded |", round(opt_ms, 3), "ms")
    print("Contention Waste  :", round(wasted_time_ms, 3), "ms extra per pass (", round(contention_slowdown, 2), "x slower than shared reduction)")

main()