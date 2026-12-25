# Convenience build; CUDA GPU and compatible NVIDIA driver required.
# This Dockerfile was added for reproducibility but NOT GPU-tested here.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
WORKDIR /workspace
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "prepare_data.py"]
