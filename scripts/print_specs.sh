echo "===== NVIDIA GPU ====="
nvidia-smi

echo "===== DRIVER VERSION ====="
cat /proc/driver/nvidia/version

echo "===== OPERATING SYSTEM ====="
cat /etc/os-release

echo "===== CUDA TOOLKIT ====="
nvcc --version

echo "===== RECOMMENDED DRIVER ====="
ubuntu-drivers devices
