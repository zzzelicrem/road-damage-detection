"""Verify the project interpreter, dependencies and GPU detection operators."""
import importlib
import sys
from pathlib import Path


def main():
    expected = Path(__file__).resolve().parents[1] / ".venv"
    if sys.version_info[:2] != (3, 12) or Path(sys.prefix) != expected:
        raise RuntimeError("Run with .venv/Scripts/python.exe (Python 3.12)")

    for module in ("ultralytics", "pytorch_grad_cam", "pandas", "matplotlib",
                   "sklearn", "streamlit", "onnx", "onnxruntime", "cv2",
                   "yaml", "tqdm", "pytest"):
        importlib.import_module(module)

    import torch
    import torchvision

    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, "
          f"torchvision {torchvision.__version__}, CUDA {torch.version.cuda}")
    print(f"torch.cuda.is_available() = {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    gpu = torch.cuda.get_device_properties(0)
    print(f"{gpu.name}, {gpu.total_memory / 2**20:.0f} MiB")
    boxes = torch.tensor([[0, 0, 8, 8], [0, 0, 8, 8]], device="cuda",
                         dtype=torch.float32)
    scores = torch.tensor([0.9, 0.5], device="cuda")
    if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("GPU NMS returned unexpected indices")
    print("Environment verified")


if __name__ == "__main__":
    main()
