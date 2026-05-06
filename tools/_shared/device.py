"""Unified device handling for all tools."""


def get_device(requested: str = "auto") -> str:
    """Resolve device string for PyTorch.

    Args:
        requested: "auto", "cpu", "cuda", "cuda:0", "cuda:1", "0", "1", "-1"

    Returns:
        PyTorch device string: "cpu" or "cuda:N"

    Usage:
        device = get_device("auto")
        model.to(device)
        gpu_id = get_device.gpu_id(device)  # 0 or -1
    """
    if requested in ("cpu", "-1"):
        return "cpu"

    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        return "cpu"

    if not has_cuda:
        return "cpu"

    if requested == "auto":
        return "cuda:0"
    if requested.isdigit():
        return f"cuda:{requested}"
    if requested.startswith("cuda"):
        return requested

    return "cuda:0"


def gpu_id(device: str) -> int:
    """Extract integer GPU ID from device string. Returns -1 for CPU."""
    if device == "cpu":
        return -1
    if ":" in device:
        return int(device.split(":")[1])
    return 0
