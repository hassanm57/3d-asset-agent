"""Smoke test for the GPU worker environment.

Run on the GPU PC:  .venv\\Scripts\\python.exe check_gpu.py
Checks that PyTorch sees CUDA, reports free VRAM, and runs a bf16 matmul
on the GPU to confirm the kernels work for this architecture.
"""

import time

import torch


def main() -> None:
    print(f"torch {torch.__version__}  (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA NOT available - check driver / torch build")

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    free, total = torch.cuda.mem_get_info(dev)
    print(f"GPU: {props.name}  sm_{props.major}{props.minor}")
    print(f"VRAM: {free / 2**30:.1f} GiB free / {total / 2**30:.1f} GiB total")

    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = a @ b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tflops = 50 * 2 * 4096**3 / dt / 1e12
    print(f"bf16 matmul: {tflops:.1f} TFLOPS")
    print(f"peak allocated: {torch.cuda.max_memory_allocated(dev) / 2**20:.0f} MiB")
    print("OK")


if __name__ == "__main__":
    main()
