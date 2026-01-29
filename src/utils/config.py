"""Configuration management using OmegaConf."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

from omegaconf import DictConfig, OmegaConf


class Config:
    """Configuration manager for the distillation project."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """Initialize configuration.
        
        Args:
            config_path: Path to configuration file.
        """
        self.config_path = config_path
        self._config = self._load_default_config()
        
        if config_path:
            self.load_config(config_path)
    
    def _load_default_config(self) -> DictConfig:
        """Load default configuration.
        
        Returns:
            Default configuration dictionary.
        """
        default_config = {
            # Data configuration
            "data": {
                "dataset": "cifar10",
                "data_dir": "./data",
                "batch_size": 32,
                "num_workers": 4,
                "image_size": 224,
                "num_classes": 10,
            },
            
            # Model configuration
            "model": {
                "teacher": {
                    "name": "resnet50",
                    "pretrained": True,
                    "num_classes": 10,
                },
                "student": {
                    "name": "resnet18",
                    "pretrained": False,
                    "num_classes": 10,
                },
            },
            
            # Training configuration
            "training": {
                "epochs": 100,
                "learning_rate": 0.001,
                "weight_decay": 1e-4,
                "scheduler": "cosine",
                "warmup_epochs": 5,
                "gradient_clip": 1.0,
                "accumulate_grad_batches": 1,
            },
            
            # Distillation configuration
            "distillation": {
                "temperature": 3.0,
                "alpha": 0.7,  # Weight for distillation loss
                "beta": 0.3,   # Weight for task loss
                "loss_type": "kl_div",  # kl_div, mse, attention_transfer
                "feature_distillation": True,
                "attention_transfer": False,
            },
            
            # Evaluation configuration
            "evaluation": {
                "metrics": ["accuracy", "top5_accuracy", "f1_score"],
                "save_predictions": True,
                "visualize_attention": False,
            },
            
            # Logging and checkpointing
            "logging": {
                "log_dir": "./logs",
                "save_dir": "./checkpoints",
                "log_interval": 100,
                "save_interval": 10,
                "use_wandb": False,
                "use_tensorboard": True,
            },
            
            # System configuration
            "system": {
                "device": "auto",  # auto, cuda, mps, cpu
                "mixed_precision": True,
                "deterministic": True,
                "seed": 42,
            },
        }
        
        return OmegaConf.create(default_config)
    
    def load_config(self, config_path: Union[str, Path]) -> None:
        """Load configuration from file.
        
        Args:
            config_path: Path to configuration file.
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        loaded_config = OmegaConf.load(config_path)
        self._config = OmegaConf.merge(self._config, loaded_config)
    
    def save_config(self, save_path: Union[str, Path]) -> None:
        """Save current configuration to file.
        
        Args:
            save_path: Path to save configuration.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self._config, save_path)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation).
            default: Default value if key not found.
            
        Returns:
            Configuration value.
        """
        return OmegaConf.select(self._config, key, default=default)
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation).
            value: Value to set.
        """
        OmegaConf.set(self._config, key, value)
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values.
        
        Args:
            updates: Dictionary of updates.
        """
        self._config = OmegaConf.merge(self._config, updates)
    
    @property
    def config(self) -> DictConfig:
        """Get the configuration object.
        
        Returns:
            Configuration object.
        """
        return self._config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary.
        
        Returns:
            Configuration as dictionary.
        """
        return OmegaConf.to_container(self._config, resolve=True)
