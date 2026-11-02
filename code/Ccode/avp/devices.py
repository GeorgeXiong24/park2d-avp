"""Shared CPU, CUDA, and Intel XPU selection without importing torch in the UI thread."""

from copy import copy
import os

DEVICE_CHOICES = ('cpu', 'cuda', 'xpu')


def resolve_device(device=None):
    """Validate explicit requests; auto-select CUDA, XPU, then CPU for training."""
    import torch
    requested = device if device is not None else os.environ.get('AVP_DEVICE')
    if requested is None:
        requested = next((name for name in ('cuda', 'xpu')
                          if getattr(torch, name, None) is not None
                          and getattr(torch, name).is_available()), 'cpu')
    selected = torch.device(requested)
    if selected.type not in DEVICE_CHOICES:
        raise ValueError('Device must be cpu, cuda, or xpu')
    if selected.type != 'cpu':
        backend = getattr(torch, selected.type, None)
        if backend is None or not backend.is_available():
            hint = ('Install the official XPU PyTorch build and a compatible Intel graphics driver.'
                    if selected.type == 'xpu' else 'Install a CUDA PyTorch build with a supported NVIDIA GPU.')
            raise ValueError(f'{selected.type.upper()} is unavailable. {hint} Choose cpu to continue without it.')
        if selected.index is not None and selected.index >= backend.device_count():
            raise ValueError(f'{selected.type.upper()} device index {selected.index} is unavailable')
    return selected


def fork_device_rng(device):
    """Restore CPU and the active accelerator RNG after temporary simulation sampling."""
    import torch
    selected = torch.device(device)
    if selected.type == 'cpu':
        return torch.random.fork_rng(devices=[])
    backend = getattr(torch, selected.type)
    index = selected.index if selected.index is not None else backend.current_device()
    return torch.random.fork_rng(devices=[index], device_type=selected.type)


def cpu_payload(value):
    """Copy nested checkpoint tensors to CPU, preserving state-dict metadata."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        result = copy(value)
        result.update((key, cpu_payload(item)) for key, item in value.items())
        return result
    if isinstance(value, list):
        return [cpu_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_payload(item) for item in value)
    return value
