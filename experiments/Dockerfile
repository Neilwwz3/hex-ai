# Minimal image to run the Hex course engine + our PPO agent + the
# Linux-only ELF opponents. CPU-only torch (no GPU needed in-container;
# the Ryzen's integrated Radeon is not exposed to the container).
FROM python:3.11-slim

# Restore AVX2 on AMD Ryzen (Intel MKL disables it on non-Intel CPUs).
ENV MKL_DEBUG_CPU_TYPE=5
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir numpy torch

WORKDIR /app
CMD ["bash"]
