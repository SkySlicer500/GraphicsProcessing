import numpy as np
import wgpu

GLSL_SHADER = """
#version 450

layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) buffer DataBuffer {
    float values[];
};

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx < uint(values.length())) {
        values[idx] = values[idx] * 2.0;
    }
}
"""

def main():
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("No compatible GPU adapter found.")

    device = adapter.request_device_sync()
    shader = device.create_shader_module(label="hello_comp", code=GLSL_SHADER)
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": shader, "entry_point": "main"},
    )

    input_data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    gpu_buffer = device.create_buffer_with_data(data=input_data, usage=usage)

    bind_group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {
                "binding": 0,
                "resource": {
                    "buffer": gpu_buffer,
                    "offset": 0,
                    "size": input_data.nbytes,
                },
            }
        ],
    )

    encoder = device.create_command_encoder()
    cpass = encoder.begin_compute_pass()
    cpass.set_pipeline(pipeline)
    cpass.set_bind_group(0, bind_group)
    cpass.dispatch_workgroups(1, 1, 1)
    cpass.end()
    device.queue.submit([encoder.finish()])

    output_data = np.frombuffer(device.queue.read_buffer(gpu_buffer), dtype=np.float32)

    print("Perform multiplication on the input array x2")
    print("Input  :", input_data)
    print("Output :", output_data)

main()
