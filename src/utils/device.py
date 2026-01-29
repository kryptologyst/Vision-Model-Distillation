"""Utility functions for device management and deterministic behavior."""

import os
import random
from typing import Optional, Union

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # For MPS (Apple Silicon)
    if hasattr(torch.backends, 'mps'):
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    """Get the best available device (CUDA -> MPS -> CPU).
    
    Returns:
        Available torch device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model.
        
    Returns:
        Number of trainable parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Get model size in MB.
    
    Args:
        model: PyTorch model.
        
    Returns:
        Model size in megabytes.
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb


def enable_mixed_precision() -> bool:
    """Check if mixed precision training is available.
    
    Returns:
        True if mixed precision is available, False otherwise.
    """
    return torch.cuda.is_available() and hasattr(torch.cuda, 'amp')


def get_memory_usage() -> dict:
    """Get current memory usage information.
    
    Returns:
        Dictionary with memory usage information.
    """
    memory_info = {}
    
    if torch.cuda.is_available():
        memory_info['cuda_allocated'] = torch.cuda.memory_allocated() / 1024**3  # GB
        memory_info['cuda_reserved'] = torch.cuda.memory_reserved() / 1024**3  # GB
        memory_info['cuda_max_allocated'] = torch.cuda.max_memory_allocated() / 1024**3  # GB
    
    return memory_info


def clear_memory() -> None:
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
