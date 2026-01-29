"""Advanced model architectures for knowledge distillation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union

import timm
from torchvision import models


class AttentionTransfer(nn.Module):
    """Attention Transfer mechanism for knowledge distillation."""
    
    def __init__(self, p: float = 2.0):
        """Initialize Attention Transfer.
        
        Args:
            p: Power for attention normalization.
        """
        super().__init__()
        self.p = p
    
    def forward(self, student_attention: torch.Tensor, teacher_attention: torch.Tensor) -> torch.Tensor:
        """Compute attention transfer loss.
        
        Args:
            student_attention: Student model attention maps.
            teacher_attention: Teacher model attention maps.
            
        Returns:
            Attention transfer loss.
        """
        # Normalize attention maps
        student_norm = F.normalize(student_attention.pow(self.p), dim=1)
        teacher_norm = F.normalize(teacher_attention.pow(self.p), dim=1)
        
        # Compute MSE loss
        loss = F.mse_loss(student_norm, teacher_norm)
        return loss


class FeatureDistillation(nn.Module):
    """Feature-level distillation with adaptive alignment."""
    
    def __init__(self, student_dim: int, teacher_dim: int, reduction: str = 'mean'):
        """Initialize Feature Distillation.
        
        Args:
            student_dim: Student feature dimension.
            teacher_dim: Teacher feature dimension.
            reduction: Reduction method for loss computation.
        """
        super().__init__()
        self.reduction = reduction
        
        # Adaptive alignment layer
        if student_dim != teacher_dim:
            self.align = nn.Linear(student_dim, teacher_dim)
        else:
            self.align = nn.Identity()
    
    def forward(self, student_features: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
        """Compute feature distillation loss.
        
        Args:
            student_features: Student model features.
            teacher_features: Teacher model features.
            
        Returns:
            Feature distillation loss.
        """
        # Align student features to teacher dimension
        aligned_features = self.align(student_features)
        
        # Compute MSE loss
        loss = F.mse_loss(aligned_features, teacher_features, reduction=self.reduction)
        return loss


class RelationalKnowledgeDistillation(nn.Module):
    """Relational Knowledge Distillation (RKD) for preserving relationships."""
    
    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        """Initialize RKD.
        
        Args:
            alpha: Weight for distance loss.
            beta: Weight for angle loss.
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, student_features: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
        """Compute RKD loss.
        
        Args:
            student_features: Student model features.
            teacher_features: Teacher model features.
            
        Returns:
            RKD loss.
        """
        # Distance loss
        student_dist = self._pairwise_distance(student_features)
        teacher_dist = self._pairwise_distance(teacher_features)
        distance_loss = F.mse_loss(student_dist, teacher_dist)
        
        # Angle loss
        student_angle = self._pairwise_angle(student_features)
        teacher_angle = self._pairwise_angle(teacher_features)
        angle_loss = F.mse_loss(student_angle, teacher_angle)
        
        total_loss = self.alpha * distance_loss + self.beta * angle_loss
        return total_loss
    
    def _pairwise_distance(self, features: torch.Tensor) -> torch.Tensor:
        """Compute pairwise distances."""
        batch_size = features.size(0)
        features = features.view(batch_size, -1)
        
        # Compute pairwise distances
        dist = torch.cdist(features, features, p=2)
        
        # Remove diagonal and get upper triangular
        mask = torch.triu(torch.ones_like(dist), diagonal=1).bool()
        return dist[mask]
    
    def _pairwise_angle(self, features: torch.Tensor) -> torch.Tensor:
        """Compute pairwise angles."""
        batch_size = features.size(0)
        features = features.view(batch_size, -1)
        
        # Normalize features
        features_norm = F.normalize(features, p=2, dim=1)
        
        # Compute cosine similarity
        cos_sim = torch.mm(features_norm, features_norm.t())
        
        # Remove diagonal and get upper triangular
        mask = torch.triu(torch.ones_like(cos_sim), diagonal=1).bool()
        return cos_sim[mask]


class ModelFactory:
    """Factory class for creating teacher and student models."""
    
    @staticmethod
    def create_model(
        model_name: str,
        num_classes: int,
        pretrained: bool = True,
        feature_extraction: bool = False
    ) -> nn.Module:
        """Create a model instance.
        
        Args:
            model_name: Name of the model architecture.
            num_classes: Number of output classes.
            pretrained: Whether to use pretrained weights.
            feature_extraction: Whether to extract features from intermediate layers.
            
        Returns:
            Model instance.
        """
        # Try timm first (more comprehensive)
        try:
            model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                global_pool='avg'
            )
        except Exception:
            # Fallback to torchvision
            if model_name == 'resnet18':
                model = models.resnet18(pretrained=pretrained, num_classes=num_classes)
            elif model_name == 'resnet34':
                model = models.resnet34(pretrained=pretrained, num_classes=num_classes)
            elif model_name == 'resnet50':
                model = models.resnet50(pretrained=pretrained, num_classes=num_classes)
            elif model_name == 'resnet101':
                model = models.resnet101(pretrained=pretrained, num_classes=num_classes)
            elif model_name == 'resnet152':
                model = models.resnet152(pretrained=pretrained, num_classes=num_classes)
            elif model_name == 'mobilenet_v2':
                model = models.mobilenet_v2(pretrained=pretrained, num_classes=num_classes)
            elif model_name == 'efficientnet_b0':
                model = models.efficientnet_b0(pretrained=pretrained, num_classes=num_classes)
            else:
                raise ValueError(f"Unsupported model: {model_name}")
        
        if feature_extraction:
            model = ModelFactory._modify_for_feature_extraction(model)
        
        return model
    
    @staticmethod
    def _modify_for_feature_extraction(model: nn.Module) -> nn.Module:
        """Modify model for feature extraction."""
        # Remove the final classification layer
        if hasattr(model, 'classifier'):
            # For models like MobileNet, EfficientNet
            model.classifier = nn.Identity()
        elif hasattr(model, 'fc'):
            # For ResNet models
            model.fc = nn.Identity()
        elif hasattr(model, 'head'):
            # For timm models
            model.head = nn.Identity()
        
        return model
    
    @staticmethod
    def get_feature_dimensions(model_name: str) -> Dict[str, int]:
        """Get feature dimensions for different models.
        
        Args:
            model_name: Name of the model architecture.
            
        Returns:
            Dictionary with feature dimensions.
        """
        dimensions = {
            'resnet18': {'features': 512},
            'resnet34': {'features': 512},
            'resnet50': {'features': 2048},
            'resnet101': {'features': 2048},
            'resnet152': {'features': 2048},
            'mobilenet_v2': {'features': 1280},
            'efficientnet_b0': {'features': 1280},
            'efficientnet_b1': {'features': 1280},
            'efficientnet_b2': {'features': 1408},
            'efficientnet_b3': {'features': 1536},
            'efficientnet_b4': {'features': 1792},
            'efficientnet_b5': {'features': 2048},
            'efficientnet_b6': {'features': 2304},
            'efficientnet_b7': {'features': 2560},
        }
        
        return dimensions.get(model_name, {'features': 2048})


class DistillationLoss(nn.Module):
    """Comprehensive distillation loss combining multiple techniques."""
    
    def __init__(
        self,
        temperature: float = 3.0,
        alpha: float = 0.7,
        beta: float = 0.3,
        loss_type: str = 'kl_div',
        feature_distillation: bool = True,
        attention_transfer: bool = False,
        relational_kd: bool = False,
        student_feature_dim: Optional[int] = None,
        teacher_feature_dim: Optional[int] = None,
    ):
        """Initialize distillation loss.
        
        Args:
            temperature: Temperature for knowledge distillation.
            alpha: Weight for distillation loss.
            beta: Weight for task loss.
            loss_type: Type of distillation loss ('kl_div', 'mse').
            feature_distillation: Whether to use feature distillation.
            attention_transfer: Whether to use attention transfer.
            relational_kd: Whether to use relational knowledge distillation.
            student_feature_dim: Student feature dimension.
            teacher_feature_dim: Teacher feature dimension.
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.beta = beta
        self.loss_type = loss_type
        self.feature_distillation = feature_distillation
        self.attention_transfer = attention_transfer
        self.relational_kd = relational_kd
        
        # Initialize loss components
        if loss_type == 'kl_div':
            self.distill_loss = nn.KLDivLoss(reduction='batchmean')
        else:
            self.distill_loss = nn.MSELoss()
        
        self.task_loss = nn.CrossEntropyLoss()
        
        if feature_distillation and student_feature_dim and teacher_feature_dim:
            self.feature_loss = FeatureDistillation(student_feature_dim, teacher_feature_dim)
        
        if attention_transfer:
            self.attention_loss = AttentionTransfer()
        
        if relational_kd:
            self.relational_loss = RelationalKnowledgeDistillation()
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
        student_features: Optional[torch.Tensor] = None,
        teacher_features: Optional[torch.Tensor] = None,
        student_attention: Optional[torch.Tensor] = None,
        teacher_attention: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute comprehensive distillation loss.
        
        Args:
            student_logits: Student model logits.
            teacher_logits: Teacher model logits.
            targets: Ground truth labels.
            student_features: Student model features.
            teacher_features: Teacher model features.
            student_attention: Student model attention maps.
            teacher_attention: Teacher model attention maps.
            
        Returns:
            Dictionary with individual loss components.
        """
        losses = {}
        
        # Task loss
        task_loss = self.task_loss(student_logits, targets)
        losses['task_loss'] = task_loss
        
        # Knowledge distillation loss
        if self.loss_type == 'kl_div':
            distill_loss = self.distill_loss(
                F.log_softmax(student_logits / self.temperature, dim=1),
                F.softmax(teacher_logits / self.temperature, dim=1)
            ) * (self.temperature ** 2)
        else:
            distill_loss = self.distill_loss(student_logits, teacher_logits)
        
        losses['distill_loss'] = distill_loss
        
        # Feature distillation loss
        if self.feature_distillation and student_features is not None and teacher_features is not None:
            feature_loss = self.feature_loss(student_features, teacher_features)
            losses['feature_loss'] = feature_loss
        
        # Attention transfer loss
        if self.attention_transfer and student_attention is not None and teacher_attention is not None:
            attention_loss = self.attention_loss(student_attention, teacher_attention)
            losses['attention_loss'] = attention_loss
        
        # Relational knowledge distillation loss
        if self.relational_kd and student_features is not None and teacher_features is not None:
            relational_loss = self.relational_loss(student_features, teacher_features)
            losses['relational_loss'] = relational_loss
        
        # Total loss
        total_loss = self.beta * task_loss + self.alpha * distill_loss
        
        if 'feature_loss' in losses:
            total_loss += 0.1 * losses['feature_loss']
        if 'attention_loss' in losses:
            total_loss += 0.1 * losses['attention_loss']
        if 'relational_loss' in losses:
            total_loss += 0.1 * losses['relational_loss']
        
        losses['total_loss'] = total_loss
        
        return losses
