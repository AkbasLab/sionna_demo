import platform
import sys
import time
import torch

print("=" * 55)
print("CUDA SYSTEM CHECK")
print("=" * 55)

print("Architecture:", platform.machine())
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    sys.exit("FAIL: CUDA is unavailable to PyTorch")

print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"\nGPU {i}: {props.name}")
    print("Compute capability:", torch.cuda.get_device_capability(i))
    print(f"Memory: {props.total_memory / 1024**3:.2f} GB")

device = torch.device("cuda:0")

# Check numerical correctness
a = torch.ones((1024, 1024), device=device)
b = torch.ones((1024, 1024), device=device)
c = a @ b

torch.cuda.synchronize()

assert c.is_cuda
assert torch.all(c == 1024).item()

print("\n[PASS] GPU matrix multiplication")

# Performance test
n = 2048
a = torch.randn(n, n, device=device)
b = torch.randn(n, n, device=device)

for _ in range(5):
    c = a @ b

torch.cuda.synchronize()
start = time.perf_counter()

for _ in range(50):
    c = a @ b

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

assert torch.isfinite(c).all().item()

print(f"[PASS] 50 matrix multiplications: {elapsed:.4f} s")
print(f"Average time: {elapsed / 50 * 1000:.3f} ms")

# Complex operations relevant to wireless simulations
x = torch.randn(256, 4096, dtype=torch.complex64, device=device)

y = torch.fft.fft(x)
z = torch.fft.ifft(y)

torch.cuda.synchronize()

assert torch.allclose(x, z, atol=1e-5, rtol=1e-5)

print("[PASS] Complex FFT/IFFT")
print("[PASS] Complex tensor operations")

print("\nCUDA COMPUTATION TEST PASSED")
