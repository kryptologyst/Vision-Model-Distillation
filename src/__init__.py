"""Vision Model Distillation Package."""

__version__ = "1.0.0"
__author__ = "AI Projects"
__email__ = "ai@example.com"

from .models.distillation import (
    DistillationLoss,
    AttentionTransfer,
    FeatureDistillation,
    RelationalKnowledgeDistillation,
    ModelFactory,
)

from .utils.device import (
    get_device,
    set_seed,
    count_parameters,
    get_model_size_mb,
    enable_mixed_precision,
    get_memory_usage,
    clear_memory,
)

from .utils.config import Config

from .data.dataset import DataModule, CustomDataset, create_synthetic_dataset

from .train.trainer import DistillationTrainer

from .eval.evaluator import ModelEvaluator

__all__ = [
    # Models
    "DistillationLoss",
    "AttentionTransfer", 
    "FeatureDistillation",
    "RelationalKnowledgeDistillation",
    "ModelFactory",
    
    # Utils
    "get_device",
    "set_seed",
    "count_parameters",
    "get_model_size_mb",
    "enable_mixed_precision",
    "get_memory_usage",
    "clear_memory",
    "Config",
    
    # Data
    "DataModule",
    "CustomDataset",
    "create_synthetic_dataset",
    
    # Training
    "DistillationTrainer",
    
    # Evaluation
    "ModelEvaluator",
]
