"""Training utilities for knowledge distillation."""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.distillation import DistillationLoss, ModelFactory
from ..utils.device import get_device, get_memory_usage, clear_memory
from ..utils.config import Config


class DistillationTrainer:
    """Trainer class for knowledge distillation."""
    
    def __init__(self, config: Config):
        """Initialize trainer.
        
        Args:
            config: Configuration object.
        """
        self.config = config
        self.device = get_device()
        
        # Initialize models
        self.teacher_model = None
        self.student_model = None
        
        # Initialize loss and optimizer
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        
        # Training state
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'distill_loss': [],
            'task_loss': [],
        }
    
    def setup_models(self) -> None:
        """Setup teacher and student models."""
        model_config = self.config.get('model')
        
        # Create teacher model
        teacher_config = model_config['teacher']
        self.teacher_model = ModelFactory.create_model(
            model_name=teacher_config['name'],
            num_classes=teacher_config['num_classes'],
            pretrained=teacher_config['pretrained'],
            feature_extraction=False
        )
        
        # Create student model
        student_config = model_config['student']
        self.student_model = ModelFactory.create_model(
            model_name=student_config['name'],
            num_classes=student_config['num_classes'],
            pretrained=student_config['pretrained'],
            feature_extraction=False
        )
        
        # Move models to device
        self.teacher_model = self.teacher_model.to(self.device)
        self.student_model = self.student_model.to(self.device)
        
        # Set teacher to evaluation mode
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        print(f"Teacher model: {self.config.get('model.teacher.name')}")
        print(f"Student model: {self.config.get('model.student.name')}")
        print(f"Device: {self.device}")
    
    def setup_training(self) -> None:
        """Setup training components."""
        training_config = self.config.get('training')
        distillation_config = self.config.get('distillation')
        
        # Initialize loss function
        teacher_dim = ModelFactory.get_feature_dimensions(
            self.config.get('model.teacher.name')
        )['features']
        student_dim = ModelFactory.get_feature_dimensions(
            self.config.get('model.student.name')
        )['features']
        
        self.criterion = DistillationLoss(
            temperature=distillation_config['temperature'],
            alpha=distillation_config['alpha'],
            beta=distillation_config['beta'],
            loss_type=distillation_config['loss_type'],
            feature_distillation=distillation_config['feature_distillation'],
            attention_transfer=distillation_config['attention_transfer'],
            student_feature_dim=student_dim,
            teacher_feature_dim=teacher_dim,
        )
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.student_model.parameters(),
            lr=training_config['learning_rate'],
            weight_decay=training_config['weight_decay']
        )
        
        # Initialize scheduler
        if training_config['scheduler'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=training_config['epochs']
            )
        elif training_config['scheduler'] == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        else:
            self.scheduler = None
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch.
        
        Args:
            train_loader: Training data loader.
            epoch: Current epoch number.
            
        Returns:
            Dictionary with training metrics.
        """
        self.student_model.train()
        
        total_loss = 0.0
        total_distill_loss = 0.0
        total_task_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}')
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass through teacher (no gradients)
            with torch.no_grad():
                teacher_outputs = self.teacher_model(images)
            
            # Forward pass through student
            student_outputs = self.student_model(images)
            
            # Compute loss
            loss_dict = self.criterion(
                student_logits=student_outputs,
                teacher_logits=teacher_outputs,
                targets=targets
            )
            
            loss = loss_dict['total_loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.config.get('training.gradient_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.student_model.parameters(),
                    self.config.get('training.gradient_clip')
                )
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            total_distill_loss += loss_dict['distill_loss'].item()
            total_task_loss += loss_dict['task_loss'].item()
            
            # Calculate accuracy
            _, predicted = torch.max(student_outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })
        
        # Calculate epoch metrics
        epoch_loss = total_loss / len(train_loader)
        epoch_distill_loss = total_distill_loss / len(train_loader)
        epoch_task_loss = total_task_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return {
            'loss': epoch_loss,
            'distill_loss': epoch_distill_loss,
            'task_loss': epoch_task_loss,
            'accuracy': epoch_acc
        }
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> Dict[str, float]:
        """Validate the model.
        
        Args:
            val_loader: Validation data loader.
            
        Returns:
            Dictionary with validation metrics.
        """
        self.student_model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc='Validation'):
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass through teacher
                teacher_outputs = self.teacher_model(images)
                
                # Forward pass through student
                student_outputs = self.student_model(images)
                
                # Compute loss
                loss_dict = self.criterion(
                    student_logits=student_outputs,
                    teacher_logits=teacher_outputs,
                    targets=targets
                )
                
                total_loss += loss_dict['total_loss'].item()
                
                # Calculate accuracy
                _, predicted = torch.max(student_outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        val_loss = total_loss / len(val_loader)
        val_acc = 100. * correct / total
        
        return {
            'loss': val_loss,
            'accuracy': val_acc
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: Optional[int] = None
    ) -> Dict[str, List[float]]:
        """Train the student model.
        
        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            num_epochs: Number of epochs to train.
            
        Returns:
            Training history dictionary.
        """
        if num_epochs is None:
            num_epochs = self.config.get('training.epochs')
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train for one epoch
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Update history
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['train_acc'].append(train_metrics['accuracy'])
            self.training_history['val_acc'].append(val_metrics['accuracy'])
            self.training_history['distill_loss'].append(train_metrics['distill_loss'])
            self.training_history['task_loss'].append(train_metrics['task_loss'])
            
            # Print epoch results
            print(f"Epoch {epoch+1}/{num_epochs}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.2f}%")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.2f}%")
            print(f"  Distill Loss: {train_metrics['distill_loss']:.4f}, Task Loss: {train_metrics['task_loss']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model
            if val_metrics['accuracy'] > self.best_accuracy:
                self.best_accuracy = val_metrics['accuracy']
                self.save_checkpoint(is_best=True)
                print(f"  New best accuracy: {self.best_accuracy:.2f}%")
            
            # Save checkpoint
            if (epoch + 1) % self.config.get('logging.save_interval', 10) == 0:
                self.save_checkpoint(is_best=False)
            
            # Clear memory
            clear_memory()
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        print(f"Best validation accuracy: {self.best_accuracy:.2f}%")
        
        return self.training_history
    
    def save_checkpoint(self, is_best: bool = False) -> None:
        """Save model checkpoint.
        
        Args:
            is_best: Whether this is the best model so far.
        """
        save_dir = Path(self.config.get('logging.save_dir'))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': self.current_epoch,
            'student_model_state_dict': self.student_model.state_dict(),
            'teacher_model_state_dict': self.teacher_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_accuracy': self.best_accuracy,
            'training_history': self.training_history,
            'config': self.config.to_dict(),
        }
        
        if is_best:
            torch.save(checkpoint, save_dir / 'best_model.pth')
        else:
            torch.save(checkpoint, save_dir / f'checkpoint_epoch_{self.current_epoch}.pth')
        
        # Always save latest
        torch.save(checkpoint, save_dir / 'latest_model.pth')
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.student_model.load_state_dict(checkpoint['student_model_state_dict'])
        self.teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_accuracy = checkpoint['best_accuracy']
        self.training_history = checkpoint['training_history']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        print(f"Best accuracy: {self.best_accuracy:.2f}%")
