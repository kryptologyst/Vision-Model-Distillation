"""Utility functions for logging and visualization."""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union
import torch
import torchvision.transforms as transforms
from PIL import Image


class Logger:
    """Simple logger for training metrics."""
    
    def __init__(self, log_dir: Union[str, Path]):
        """Initialize logger.
        
        Args:
            log_dir: Directory to save logs.
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': [],
        }
    
    def log_metrics(self, metrics: Dict[str, float], epoch: int) -> None:
        """Log metrics for an epoch.
        
        Args:
            metrics: Dictionary of metrics.
            epoch: Current epoch.
        """
        for key, value in metrics.items():
            if key in self.metrics:
                self.metrics[key].append(value)
        
        # Save to file
        self.save_metrics()
    
    def save_metrics(self) -> None:
        """Save metrics to JSON file."""
        metrics_path = self.log_dir / 'metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def load_metrics(self) -> Dict[str, List[float]]:
        """Load metrics from JSON file.
        
        Returns:
            Dictionary of metrics.
        """
        metrics_path = self.log_dir / 'metrics.json'
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                self.metrics = json.load(f)
        return self.metrics


class Visualizer:
    """Visualization utilities for training and evaluation."""
    
    def __init__(self, save_dir: Union[str, Path]):
        """Initialize visualizer.
        
        Args:
            save_dir: Directory to save visualizations.
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_training_curves(
        self,
        metrics: Dict[str, List[float]],
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot training curves.
        
        Args:
            metrics: Dictionary of training metrics.
            save_path: Path to save the plot.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(metrics['train_loss']) + 1)
        
        # Loss curves
        axes[0, 0].plot(epochs, metrics['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(epochs, metrics['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy curves
        axes[0, 1].plot(epochs, metrics['train_acc'], label='Train Accuracy', linewidth=2)
        axes[0, 1].plot(epochs, metrics['val_acc'], label='Validation Accuracy', linewidth=2)
        axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate
        if 'learning_rate' in metrics and metrics['learning_rate']:
            axes[1, 0].plot(epochs, metrics['learning_rate'], linewidth=2, color='red')
            axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'Learning rate data not available', 
                          ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        
        # Loss components (if available)
        if 'distill_loss' in metrics and 'task_loss' in metrics:
            axes[1, 1].plot(epochs, metrics['distill_loss'], label='Distillation Loss', linewidth=2)
            axes[1, 1].plot(epochs, metrics['task_loss'], label='Task Loss', linewidth=2)
            axes[1, 1].set_title('Loss Components', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'Loss components not available', 
                          ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Loss Components', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.save_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_model_comparison(
        self,
        teacher_metrics: Dict[str, float],
        student_metrics: Dict[str, float],
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot model comparison.
        
        Args:
            teacher_metrics: Teacher model metrics.
            student_metrics: Student model metrics.
            save_path: Path to save the plot.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy comparison
        models = ['Teacher', 'Student']
        accuracies = [teacher_metrics['accuracy'], student_metrics['accuracy']]
        top5_accuracies = [teacher_metrics['top5_accuracy'], student_metrics['top5_accuracy']]
        
        x = np.arange(len(models))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, accuracies, width, label='Top-1 Accuracy', alpha=0.8)
        axes[0, 0].bar(x + width/2, top5_accuracies, width, label='Top-5 Accuracy', alpha=0.8)
        axes[0, 0].set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(models)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Performance gap
        accuracy_gap = teacher_metrics['accuracy'] - student_metrics['accuracy']
        top5_gap = teacher_metrics['top5_accuracy'] - student_metrics['top5_accuracy']
        
        gaps = [accuracy_gap, top5_gap]
        gap_labels = ['Top-1 Gap', 'Top-5 Gap']
        
        bars = axes[0, 1].bar(gap_labels, gaps, alpha=0.8, color=['red', 'orange'])
        axes[0, 1].set_title('Performance Gap (Teacher - Student)', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylabel('Accuracy Gap')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, gap in zip(bars, gaps):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                          f'{gap:.3f}', ha='center', va='bottom')
        
        # Efficiency comparison
        teacher_time = teacher_metrics['inference_time_per_sample'] * 1000  # Convert to ms
        student_time = student_metrics['inference_time_per_sample'] * 1000
        
        times = [teacher_time, student_time]
        bars = axes[1, 0].bar(models, times, alpha=0.8, color=['blue', 'green'])
        axes[1, 0].set_title('Inference Time Comparison', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('Inference Time (ms)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, time in zip(bars, times):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                          f'{time:.2f}', ha='center', va='bottom')
        
        # Speedup
        speedup = teacher_time / student_time
        axes[1, 1].bar(['Speedup'], [speedup], alpha=0.8, color='purple')
        axes[1, 1].set_title('Speedup Factor', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Speedup (x)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add value label
        axes[1, 1].text(0, speedup, f'{speedup:.2f}x', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.save_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_confusion_matrix(
        self,
        y_true: List[int],
        y_pred: List[int],
        class_names: List[str],
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Plot confusion matrix.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            class_names: List of class names.
            save_path: Path to save the plot.
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.save_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def visualize_predictions(
        self,
        images: torch.Tensor,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        class_names: List[str],
        num_samples: int = 16,
        save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """Visualize model predictions.
        
        Args:
            images: Input images.
            predictions: Model predictions.
            targets: Ground truth labels.
            class_names: List of class names.
            num_samples: Number of samples to visualize.
            save_path: Path to save the plot.
        """
        # Denormalize images
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        
        images_denorm = images * std.view(1, 3, 1, 1) + mean.view(1, 3, 1, 1)
        images_denorm = torch.clamp(images_denorm, 0, 1)
        
        # Select random samples
        indices = torch.randperm(len(images))[:num_samples]
        selected_images = images_denorm[indices]
        selected_predictions = predictions[indices]
        selected_targets = targets[indices]
        
        # Create grid
        rows = int(np.sqrt(num_samples))
        cols = int(np.ceil(num_samples / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = axes.flatten() if num_samples > 1 else [axes]
        
        for i in range(num_samples):
            if i < len(selected_images):
                # Display image
                img = selected_images[i].permute(1, 2, 0).numpy()
                axes[i].imshow(img)
                
                # Set title with prediction and ground truth
                pred_class = class_names[selected_predictions[i]]
                true_class = class_names[selected_targets[i]]
                color = 'green' if selected_predictions[i] == selected_targets[i] else 'red'
                
                axes[i].set_title(f'Pred: {pred_class}\nTrue: {true_class}', 
                                color=color, fontweight='bold')
                axes[i].axis('off')
            else:
                axes[i].axis('off')
        
        plt.suptitle('Model Predictions', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.save_dir / 'predictions.png', dpi=300, bbox_inches='tight')
        
        plt.close()


def create_gif_from_images(
    image_paths: List[Union[str, Path]],
    output_path: Union[str, Path],
    duration: int = 500
) -> None:
    """Create GIF from list of images.
    
    Args:
        image_paths: List of image paths.
        output_path: Output GIF path.
        duration: Duration per frame in milliseconds.
    """
    from PIL import Image
    
    images = []
    for path in image_paths:
        img = Image.open(path)
        images.append(img)
    
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0
    )


def save_model_summary(
    model: torch.nn.Module,
    input_size: tuple,
    save_path: Union[str, Path]
) -> None:
    """Save model summary to file.
    
    Args:
        model: PyTorch model.
        input_size: Input tensor size.
        save_path: Path to save summary.
    """
    from torchsummary import summary
    
    summary_str = str(summary(model, input_size, verbose=0))
    
    with open(save_path, 'w') as f:
        f.write(summary_str)
