import math
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import wgpu

BATCH_SIZE = 512
IN_DIM = 64
HIDDEN_DIM = 128
OUT_DIM = 16
WARMUP_RUNS = 5
TIMED_RUNS = 20

GLSL_LINEAR_SHADER = """
#version 450

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std140, set = 0, binding = 0) uniform LayerParams {
    uint batch_size;
    uint in_dim;
    uint out_dim;
    uint apply_relu;
};

layout(std430, set = 0, binding = 1) readonly buffer InputBuf {
    float x[];
};

layout(std430, set = 0, binding = 2) readonly buffer WeightBuf {
    float w[];
};

layout(std430, set = 0, binding = 3) readonly buffer BiasBuf {
    float b[];
};

layout(std430, set = 0, binding = 4) buffer OutputBuf {
    float y[];
};

void main() {
    uint out_col = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y;
    if (row >= batch_size || out_col >= out_dim) {
        return;
    }

    float acc = b[out_col];
    uint x_base = row * in_dim;
    uint w_base = out_col * in_dim;
    for (uint k = 0u; k < in_dim; k++) {
        acc = fma(x[x_base + k], w[w_base + k], acc);
    }

    if (apply_relu != 0u && acc < 0.0) {
        acc = 0.0;
    }
    y[row * out_dim + out_col] = acc;
}
"""

# Run and time the sequential network using PyTorch.
def benchmark_pytorch(model: nn.Module, x_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
    is_cuda = x_tensor.device.type == "cuda"
    times_ms = []
    with torch.inference_mode():
        for run_idx in range(WARMUP_RUNS + TIMED_RUNS):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            out = model(x_tensor)
            if is_cuda:
                torch.cuda.synchronize()
            dt_ns = time.perf_counter_ns() - t0
            if run_idx >= WARMUP_RUNS:
                times_ms.append(dt_ns / 1e6)

    return out.detach().cpu().numpy(), float(np.median(times_ms))


# Run and time the same sequential network using GLSL
def benchmark_glsl(
    x_np: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, float, str, bool]:
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("No compatible GPU adapter found.")

    use_hw_ts = "timestamp-query" in adapter.features
    device = adapter.request_device_sync(
        required_features=["timestamp-query"] if use_hw_ts else []
    )

    shader = device.create_shader_module(label="linear_relu_comp", code=GLSL_LINEAR_SHADER)
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": shader, "entry_point": "main"},
    )

    usage = wgpu.BufferUsage
    x_buf = device.create_buffer_with_data(data=x_np, usage=usage.STORAGE)
    h_buf = device.create_buffer(size=BATCH_SIZE * HIDDEN_DIM * 4, usage=usage.STORAGE)
    y_buf = device.create_buffer(
        size=BATCH_SIZE * OUT_DIM * 4,
        usage=usage.STORAGE | usage.COPY_SRC,
    )

    w1_buf = device.create_buffer_with_data(data=w1, usage=usage.STORAGE)
    b1_buf = device.create_buffer_with_data(data=b1, usage=usage.STORAGE)
    p1_buf = device.create_buffer_with_data(
        data=struct.pack("4I", BATCH_SIZE, IN_DIM, HIDDEN_DIM, 1),
        usage=usage.UNIFORM,
    )

    w2_buf = device.create_buffer_with_data(data=w2, usage=usage.STORAGE)
    b2_buf = device.create_buffer_with_data(data=b2, usage=usage.STORAGE)
    p2_buf = device.create_buffer_with_data(
        data=struct.pack("4I", BATCH_SIZE, HIDDEN_DIM, OUT_DIM, 0),
        usage=usage.UNIFORM,
    )

    layout = pipeline.get_bind_group_layout(0)
    bg1 = device.create_bind_group(
        layout=layout,
        entries=[
            {"binding": 0, "resource": {"buffer": p1_buf, "offset": 0, "size": 16}},
            {"binding": 1, "resource": {"buffer": x_buf, "offset": 0, "size": x_np.nbytes}},
            {"binding": 2, "resource": {"buffer": w1_buf, "offset": 0, "size": w1.nbytes}},
            {"binding": 3, "resource": {"buffer": b1_buf, "offset": 0, "size": b1.nbytes}},
            {"binding": 4, "resource": {"buffer": h_buf, "offset": 0, "size": BATCH_SIZE * HIDDEN_DIM * 4}},
        ],
    )
    bg2 = device.create_bind_group(
        layout=layout,
        entries=[
            {"binding": 0, "resource": {"buffer": p2_buf, "offset": 0, "size": 16}},
            {"binding": 1, "resource": {"buffer": h_buf, "offset": 0, "size": BATCH_SIZE * HIDDEN_DIM * 4}},
            {"binding": 2, "resource": {"buffer": w2_buf, "offset": 0, "size": w2.nbytes}},
            {"binding": 3, "resource": {"buffer": b2_buf, "offset": 0, "size": b2.nbytes}},
            {"binding": 4, "resource": {"buffer": y_buf, "offset": 0, "size": BATCH_SIZE * OUT_DIM * 4}},
        ],
    )

    query_set = None
    ts_resolve_buf = None
    ts_kw1 = {}
    ts_kw2 = {}
    if use_hw_ts:
        query_set = device.create_query_set(type="timestamp", count=4)
        ts_resolve_buf = device.create_buffer(
            size=32,
            usage=usage.QUERY_RESOLVE | usage.COPY_SRC,
        )
        ts_kw1["timestamp_writes"] = {
            "query_set": query_set,
            "beginning_of_pass_write_index": 0,
            "end_of_pass_write_index": 1,
        }
        ts_kw2["timestamp_writes"] = {
            "query_set": query_set,
            "beginning_of_pass_write_index": 2,
            "end_of_pass_write_index": 3,
        }

    wg_x1 = math.ceil(HIDDEN_DIM / 16)
    wg_x2 = math.ceil(OUT_DIM / 16)
    wg_y = math.ceil(BATCH_SIZE / 16)

    times_ms = []
    for run_idx in range(WARMUP_RUNS + TIMED_RUNS):
        encoder = device.create_command_encoder()

        pass1 = encoder.begin_compute_pass(**ts_kw1)
        pass1.set_pipeline(pipeline)
        pass1.set_bind_group(0, bg1)
        pass1.dispatch_workgroups(wg_x1, wg_y, 1)
        pass1.end()

        pass2 = encoder.begin_compute_pass(**ts_kw2)
        pass2.set_pipeline(pipeline)
        pass2.set_bind_group(0, bg2)
        pass2.dispatch_workgroups(wg_x2, wg_y, 1)
        pass2.end()

        if use_hw_ts:
            encoder.resolve_query_set(query_set, 0, 4, ts_resolve_buf, 0)

        t0 = time.perf_counter_ns()
        device.queue.submit([encoder.finish()])

        if use_hw_ts:
            ts = np.frombuffer(device.queue.read_buffer(ts_resolve_buf), dtype=np.uint64)
            dt1 = int(ts[1]) - int(ts[0])
            dt2 = int(ts[3]) - int(ts[2])
            dt_ns = (dt1 + dt2) if (dt1 > 0 and dt2 > 0) else (time.perf_counter_ns() - t0)
        else:
            _ = device.queue.read_buffer(y_buf, 0, 4)
            dt_ns = time.perf_counter_ns() - t0

        if run_idx >= WARMUP_RUNS:
            times_ms.append(dt_ns / 1e6)

    glsl_out = np.frombuffer(device.queue.read_buffer(y_buf), dtype=np.float32).reshape(
        BATCH_SIZE, OUT_DIM
    )
    adapter_name = str(getattr(adapter, "summary", adapter.info))
    return glsl_out, float(np.median(times_ms)), adapter_name, use_hw_ts


def main():
    torch.manual_seed(0)
    torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = nn.Sequential(
        nn.Linear(IN_DIM, HIDDEN_DIM),
        nn.ReLU(),
        nn.Linear(HIDDEN_DIM, OUT_DIM),
    ).to(torch_device).eval()

    x_tensor = torch.randn(BATCH_SIZE, IN_DIM, dtype=torch.float32, device=torch_device)
    x_np = np.ascontiguousarray(x_tensor.detach().cpu().numpy(), dtype=np.float32)

    w1 = np.ascontiguousarray(model[0].weight.detach().cpu().numpy(), dtype=np.float32)
    b1 = np.ascontiguousarray(model[0].bias.detach().cpu().numpy(), dtype=np.float32)
    w2 = np.ascontiguousarray(model[2].weight.detach().cpu().numpy(), dtype=np.float32)
    b2 = np.ascontiguousarray(model[2].bias.detach().cpu().numpy(), dtype=np.float32)

    torch_out, torch_ms = benchmark_pytorch(model, x_tensor)
    glsl_out, glsl_ms, gpu_name, use_hw_ts = benchmark_glsl(x_np, w1, b1, w2, b2)

    max_diff = float(np.max(np.abs(torch_out - glsl_out)))
    flops = 2 * BATCH_SIZE * (IN_DIM * HIDDEN_DIM + HIDDEN_DIM * OUT_DIM)

    print("Network     : Linear(", IN_DIM, "->", HIDDEN_DIM, ") -> ReLU -> Linear(", HIDDEN_DIM, "->", OUT_DIM, "), batch=", BATCH_SIZE)
    print("PyTorch Dev :", torch_device, "| Median:", round(torch_ms, 3), "ms |", round(flops / (torch_ms * 1e6), 2), "GFLOP/s")
    print("GLSL GPU    :", gpu_name, "| Timer:", "HW" if use_hw_ts else "CPU")
    print("GLSL Pass   : Median:", round(glsl_ms, 3), "ms |", round(flops / (glsl_ms * 1e6), 2), "GFLOP/s")
    print("Max |Diff|  :", max_diff, "| Match (atol=1e-4):", bool(np.allclose(torch_out, glsl_out, atol=1e-4)))

main()