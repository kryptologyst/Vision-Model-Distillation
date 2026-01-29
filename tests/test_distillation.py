"""Test suite for the vision model distillation framework."""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.distillation import (
    DistillationLoss, AttentionTransfer, FeatureDistillation,
    RelationalKnowledgeDistillation, ModelFactory
)
from src.utils.device import get_device, count_parameters, get_model_size_mb
from src.utils.config import Config
from src.data.dataset import DataModule, create_synthetic_dataset


class TestDistillationLoss:
    """Test distillation loss functions."""
    
    def test_kl_div_loss(self):
        """Test KL divergence distillation loss."""
        criterion = DistillationLoss(
            temperature=3.0,
            alpha=0.7,
            beta=0.3,
            loss_type='kl_div'
        )
        
        batch_size, num_classes = 32, 10
        student_logits = torch.randn(batch_size, num_classes)
        teacher_logits = torch.randn(batch_size, num_classes)
        targets = torch.randint(0, num_classes, (batch_size,))
        
        losses = criterion(student_logits, teacher_logits, targets)
        
        assert 'total_loss' in losses
        assert 'distill_loss' in losses
        assert 'task_loss' in losses
        assert losses['total_loss'] > 0
    
    def test_mse_loss(self):
        """Test MSE distillation loss."""
        criterion = DistillationLoss(
            temperature=3.0,
            alpha=0.7,
            beta=0.3,
            loss_type='mse'
        )
        
        batch_size, num_classes = 32, 10
        student_logits = torch.randn(batch_size, num_classes)
        teacher_logits = torch.randn(batch_size, num_classes)
        targets = torch.randint(0, num_classes, (batch_size,))
        
        losses = criterion(student_logits, teacher_logits, targets)
        
        assert 'total_loss' in losses
        assert losses['total_loss'] > 0
    
    def test_feature_distillation(self):
        """Test feature distillation."""
        criterion = DistillationLoss(
            temperature=3.0,
            alpha=0.7,
            beta=0.3,
            feature_distillation=True,
            student_feature_dim=512,
            teacher_feature_dim=2048
        )
        
        batch_size = 32
        student_logits = torch.randn(batch_size, 10)
        teacher_logits = torch.randn(batch_size, 10)
        targets = torch.randint(0, 10, (batch_size,))
        student_features = torch.randn(batch_size, 512)
        teacher_features = torch.randn(batch_size, 2048)
        
        losses = criterion(
            student_logits, teacher_logits, targets,
            student_features, teacher_features
        )
        
        assert 'feature_loss' in losses
        assert losses['feature_loss'] > 0


class TestAttentionTransfer:
    """Test attention transfer mechanism."""
    
    def test_attention_transfer(self):
        """Test attention transfer loss."""
        attention_transfer = AttentionTransfer(p=2.0)
        
        batch_size, channels, height, width = 4, 64, 32, 32
        student_attention = torch.randn(batch_size, channels, height, width)
        teacher_attention = torch.randn(batch_size, channels, height, width)
        
        loss = attention_transfer(student_attention, teacher_attention)
        
        assert loss > 0
        assert loss.requires_grad


class TestFeatureDistillation:
    """Test feature distillation."""
    
    def test_feature_distillation_same_dim(self):
        """Test feature distillation with same dimensions."""
        feature_distillation = FeatureDistillation(512, 512)
        
        batch_size = 32
        student_features = torch.randn(batch_size, 512)
        teacher_features = torch.randn(batch_size, 512)
        
        loss = feature_distillation(student_features, teacher_features)
        
        assert loss > 0
        assert loss.requires_grad
    
    def test_feature_distillation_different_dim(self):
        """Test feature distillation with different dimensions."""
        feature_distillation = FeatureDistillation(512, 2048)
        
        batch_size = 32
        student_features = torch.randn(batch_size, 512)
        teacher_features = torch.randn(batch_size, 2048)
        
        loss = feature_distillation(student_features, teacher_features)
        
        assert loss > 0
        assert loss.requires_grad


class TestRelationalKnowledgeDistillation:
    """Test relational knowledge distillation."""
    
    def test_relational_kd(self):
        """Test relational knowledge distillation."""
        rkd = RelationalKnowledgeDistillation(alpha=1.0, beta=1.0)
        
        batch_size = 8
        student_features = torch.randn(batch_size, 512)
        teacher_features = torch.randn(batch_size, 512)
        
        loss = rkd(student_features, teacher_features)
        
        assert loss > 0
        assert loss.requires_grad


class TestModelFactory:
    """Test model factory."""
    
    def test_create_resnet_models(self):
        """Test creating ResNet models."""
        teacher = ModelFactory.create_model('resnet50', 10, pretrained=False)
        student = ModelFactory.create_model('resnet18', 10, pretrained=False)
        
        assert isinstance(teacher, nn.Module)
        assert isinstance(student, nn.Module)
        
        # Test forward pass
        batch_size = 4
        x = torch.randn(batch_size, 3, 224, 224)
        
        teacher_output = teacher(x)
        student_output = student(x)
        
        assert teacher_output.shape == (batch_size, 10)
        assert student_output.shape == (batch_size, 10)
    
    def test_get_feature_dimensions(self):
        """Test getting feature dimensions."""
        dimensions = ModelFactory.get_feature_dimensions('resnet50')
        
        assert 'features' in dimensions
        assert dimensions['features'] == 2048


class TestDeviceUtils:
    """Test device utility functions."""
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        
        assert isinstance(device, torch.device)
        assert device.type in ['cuda', 'mps', 'cpu']
    
    def test_count_parameters(self):
        """Test parameter counting."""
        model = nn.Linear(10, 5)
        num_params = count_parameters(model)
        
        assert num_params == 55  # 10*5 + 5 (bias)
    
    def test_get_model_size_mb(self):
        """Test model size calculation."""
        model = nn.Linear(1000, 100)
        size_mb = get_model_size_mb(model)
        
        assert size_mb > 0
        assert isinstance(size_mb, float)


class TestConfig:
    """Test configuration management."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = Config()
        
        assert config.get('data.dataset') == 'cifar10'
        assert config.get('model.teacher.name') == 'resnet50'
        assert config.get('training.epochs') == 100
    
    def test_config_override(self):
        """Test configuration override."""
        config = Config()
        config.set('data.dataset', 'cifar100')
        
        assert config.get('data.dataset') == 'cifar100'
    
    def test_config_update(self):
        """Test configuration update."""
        config = Config()
        updates = {
            'data': {'dataset': 'imagenet', 'batch_size': 64},
            'training': {'epochs': 50}
        }
        config.update(updates)
        
        assert config.get('data.dataset') == 'imagenet'
        assert config.get('data.batch_size') == 64
        assert config.get('training.epochs') == 50


class TestDataModule:
    """Test data module."""
    
    def test_synthetic_dataset_creation(self):
        """Test synthetic dataset creation."""
        import tempfile
        import shutil
        
        with tempfile.TemporaryDirectory() as temp_dir:
            create_synthetic_dataset(
                num_samples=10,
                num_classes=3,
                image_size=64,
                save_dir=temp_dir
            )
            
            # Check if directories were created
            for i in range(3):
                class_dir = Path(temp_dir) / f'class_{i}'
                assert class_dir.exists()
                assert len(list(class_dir.glob('*.png'))) == 10
    
    def test_data_module_initialization(self):
        """Test data module initialization."""
        config = {
            'dataset': 'cifar10',
            'data_dir': './data',
            'batch_size': 32,
            'num_workers': 2,
            'image_size': 224,
            'num_classes': 10
        }
        
        data_module = DataModule(config)
        
        assert data_module.dataset_name == 'cifar10'
        assert data_module.batch_size == 32
        assert data_module.num_classes == 10


if __name__ == '__main__':
    pytest.main([__file__])
