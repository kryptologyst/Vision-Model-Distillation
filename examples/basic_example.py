"""Example script demonstrating knowledge distillation."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
from src.models.distillation import ModelFactory, DistillationLoss
from src.utils.device import get_device, set_seed
from src.utils.config import Config


def main():
    """Demonstrate basic knowledge distillation."""
    print("Knowledge Distillation Example")
    print("=" * 40)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create teacher and student models
    print("\nCreating models...")
    teacher = ModelFactory.create_model('resnet50', num_classes=10, pretrained=False)
    student = ModelFactory.create_model('resnet18', num_classes=10, pretrained=False)
    
    teacher = teacher.to(device)
    student = student.to(device)
    
    # Set teacher to evaluation mode
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    
    print(f"Teacher model: ResNet50")
    print(f"Student model: ResNet18")
    
    # Create distillation loss
    criterion = DistillationLoss(
        temperature=3.0,
        alpha=0.7,
        beta=0.3,
        loss_type='kl_div'
    )
    
    # Create sample data
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224).to(device)
    targets = torch.randint(0, 10, (batch_size,)).to(device)
    
    print(f"\nSample batch size: {batch_size}")
    
    # Forward pass
    print("\nRunning forward pass...")
    with torch.no_grad():
        teacher_outputs = teacher(images)
    
    student_outputs = student(images)
    
    # Compute loss
    losses = criterion(student_outputs, teacher_outputs, targets)
    
    print(f"Total loss: {losses['total_loss']:.4f}")
    print(f"Distillation loss: {losses['distill_loss']:.4f}")
    print(f"Task loss: {losses['task_loss']:.4f}")
    
    # Get predictions
    teacher_pred = torch.argmax(teacher_outputs, dim=1)
    student_pred = torch.argmax(student_outputs, dim=1)
    
    print(f"\nTeacher predictions: {teacher_pred.cpu().numpy()}")
    print(f"Student predictions: {student_pred.cpu().numpy()}")
    print(f"Ground truth: {targets.cpu().numpy()}")
    
    # Calculate agreement
    agreement = (teacher_pred == student_pred).float().mean()
    print(f"Prediction agreement: {agreement:.2%}")
    
    print("\nExample completed successfully!")


if __name__ == '__main__':
    main()
