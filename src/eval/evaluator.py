"""Evaluation utilities for knowledge distillation."""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from tqdm import tqdm

from ..models.distillation import ModelFactory
from ..utils.device import get_device, get_memory_usage


class ModelEvaluator:
    """Evaluator class for model performance assessment."""
    
    def __init__(self, config: Dict):
        """Initialize evaluator.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config
        self.device = get_device()
        self.class_names = None
    
    def evaluate_model(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        model_name: str = "Model"
    ) -> Dict[str, float]:
        """Evaluate model performance.
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            model_name: Name of the model for logging.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        model.eval()
        
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        total_inference_time = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for images, targets in tqdm(test_loader, desc=f"Evaluating {model_name}"):
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Measure inference time
                start_time = time.time()
                outputs = model(images)
                inference_time = time.time() - start_time
                
                total_inference_time += inference_time
                total_samples += images.size(0)
                
                # Get predictions
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        metrics = self._calculate_metrics(
            all_targets, all_predictions, all_probabilities
        )
        
        # Add efficiency metrics
        metrics['inference_time_per_sample'] = total_inference_time / total_samples
        metrics['throughput_fps'] = total_samples / total_inference_time
        metrics['total_samples'] = total_samples
        
        return metrics
    
    def _calculate_metrics(
        self,
        targets: List[int],
        predictions: List[int],
        probabilities: List[np.ndarray]
    ) -> Dict[str, float]:
        """Calculate evaluation metrics.
        
        Args:
            targets: Ground truth labels.
            predictions: Predicted labels.
            probabilities: Prediction probabilities.
            
        Returns:
            Dictionary with metrics.
        """
        targets = np.array(targets)
        predictions = np.array(predictions)
        probabilities = np.array(probabilities)
        
        # Basic accuracy metrics
        accuracy = accuracy_score(targets, predictions)
        
        # Top-5 accuracy
        top5_accuracy = self._calculate_top_k_accuracy(targets, probabilities, k=5)
        
        # Precision, recall, F1-score
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, predictions, average='weighted'
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            targets, predictions, average=None
        )
        
        metrics = {
            'accuracy': accuracy,
            'top5_accuracy': top5_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class.tolist(),
            'recall_per_class': recall_per_class.tolist(),
            'f1_per_class': f1_per_class.tolist(),
        }
        
        return metrics
    
    def _calculate_top_k_accuracy(
        self,
        targets: np.ndarray,
        probabilities: np.ndarray,
        k: int = 5
    ) -> float:
        """Calculate top-k accuracy.
        
        Args:
            targets: Ground truth labels.
            probabilities: Prediction probabilities.
            k: Number of top predictions to consider.
            
        Returns:
            Top-k accuracy.
        """
        top_k_predictions = np.argsort(probabilities, axis=1)[:, -k:]
        correct = 0
        
        for i, target in enumerate(targets):
            if target in top_k_predictions[i]:
                correct += 1
        
        return correct / len(targets)
    
    def compare_models(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        test_loader: DataLoader,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """Compare teacher and student model performance.
        
        Args:
            teacher_model: Teacher model.
            student_model: Student model.
            test_loader: Test data loader.
            class_names: List of class names.
            
        Returns:
            Dictionary with comparison results.
        """
        self.class_names = class_names
        
        print("Evaluating Teacher Model...")
        teacher_metrics = self.evaluate_model(teacher_model, test_loader, "Teacher")
        
        print("Evaluating Student Model...")
        student_metrics = self.evaluate_model(student_model, test_loader, "Student")
        
        # Calculate performance gap
        performance_gap = {
            'accuracy_gap': teacher_metrics['accuracy'] - student_metrics['accuracy'],
            'top5_accuracy_gap': teacher_metrics['top5_accuracy'] - student_metrics['top5_accuracy'],
            'f1_gap': teacher_metrics['f1_score'] - student_metrics['f1_score'],
        }
        
        # Calculate efficiency improvements
        efficiency_improvement = {
            'speedup': teacher_metrics['inference_time_per_sample'] / student_metrics['inference_time_per_sample'],
            'throughput_improvement': student_metrics['throughput_fps'] / teacher_metrics['throughput_fps'],
        }
        
        results = {
            'teacher': teacher_metrics,
            'student': student_metrics,
            'performance_gap': performance_gap,
            'efficiency_improvement': efficiency_improvement,
        }
        
        return results
    
    def generate_classification_report(
        self,
        targets: List[int],
        predictions: List[int],
        class_names: Optional[List[str]] = None
    ) -> str:
        """Generate detailed classification report.
        
        Args:
            targets: Ground truth labels.
            predictions: Predicted labels.
            class_names: List of class names.
            
        Returns:
            Classification report string.
        """
        if class_names is None:
            class_names = [f'Class_{i}' for i in range(max(targets) + 1)]
        
        report = classification_report(
            targets, predictions,
            target_names=class_names,
            digits=4
        )
        
        return report
    
    def analyze_prediction_agreement(
        self,
        teacher_predictions: List[int],
        student_predictions: List[int],
        targets: List[int]
    ) -> Dict[str, float]:
        """Analyze agreement between teacher and student predictions.
        
        Args:
            teacher_predictions: Teacher model predictions.
            student_predictions: Student model predictions.
            targets: Ground truth labels.
            
        Returns:
            Dictionary with agreement metrics.
        """
        teacher_predictions = np.array(teacher_predictions)
        student_predictions = np.array(student_predictions)
        targets = np.array(targets)
        
        # Overall agreement
        overall_agreement = np.mean(teacher_predictions == student_predictions)
        
        # Agreement on correct predictions
        teacher_correct = teacher_predictions == targets
        student_correct = student_predictions == targets
        
        both_correct = teacher_correct & student_correct
        both_wrong = ~teacher_correct & ~student_correct
        
        agreement_on_correct = np.sum(both_correct) / np.sum(teacher_correct) if np.sum(teacher_correct) > 0 else 0
        agreement_on_wrong = np.sum(both_wrong) / np.sum(~teacher_correct) if np.sum(~teacher_correct) > 0 else 0
        
        # Student accuracy when teacher is correct
        student_acc_when_teacher_correct = np.sum(both_correct) / np.sum(teacher_correct) if np.sum(teacher_correct) > 0 else 0
        
        # Student accuracy when teacher is wrong
        teacher_wrong_mask = ~teacher_correct
        student_acc_when_teacher_wrong = np.sum(student_correct[teacher_wrong_mask]) / np.sum(teacher_wrong_mask) if np.sum(teacher_wrong_mask) > 0 else 0
        
        return {
            'overall_agreement': overall_agreement,
            'agreement_on_correct': agreement_on_correct,
            'agreement_on_wrong': agreement_on_wrong,
            'student_acc_when_teacher_correct': student_acc_when_teacher_correct,
            'student_acc_when_teacher_wrong': student_acc_when_teacher_wrong,
        }
    
    def save_evaluation_results(
        self,
        results: Dict[str, Dict[str, float]],
        save_path: Union[str, Path]
    ) -> None:
        """Save evaluation results to file.
        
        Args:
            results: Evaluation results dictionary.
            save_path: Path to save results.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        results_serializable = convert_numpy(results)
        
        import json
        with open(save_path, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        print(f"Evaluation results saved to {save_path}")
    
    def print_evaluation_summary(self, results: Dict[str, Dict[str, float]]) -> None:
        """Print evaluation summary.
        
        Args:
            results: Evaluation results dictionary.
        """
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        # Teacher metrics
        teacher_metrics = results['teacher']
        print(f"\nTeacher Model Performance:")
        print(f"  Accuracy: {teacher_metrics['accuracy']:.4f}")
        print(f"  Top-5 Accuracy: {teacher_metrics['top5_accuracy']:.4f}")
        print(f"  F1-Score: {teacher_metrics['f1_score']:.4f}")
        print(f"  Inference Time: {teacher_metrics['inference_time_per_sample']*1000:.2f} ms")
        print(f"  Throughput: {teacher_metrics['throughput_fps']:.2f} FPS")
        
        # Student metrics
        student_metrics = results['student']
        print(f"\nStudent Model Performance:")
        print(f"  Accuracy: {student_metrics['accuracy']:.4f}")
        print(f"  Top-5 Accuracy: {student_metrics['top5_accuracy']:.4f}")
        print(f"  F1-Score: {student_metrics['f1_score']:.4f}")
        print(f"  Inference Time: {student_metrics['inference_time_per_sample']*1000:.2f} ms")
        print(f"  Throughput: {student_metrics['throughput_fps']:.2f} FPS")
        
        # Performance gap
        performance_gap = results['performance_gap']
        print(f"\nPerformance Gap (Teacher - Student):")
        print(f"  Accuracy Gap: {performance_gap['accuracy_gap']:.4f}")
        print(f"  Top-5 Accuracy Gap: {performance_gap['top5_accuracy_gap']:.4f}")
        print(f"  F1-Score Gap: {performance_gap['f1_gap']:.4f}")
        
        # Efficiency improvement
        efficiency_improvement = results['efficiency_improvement']
        print(f"\nEfficiency Improvement:")
        print(f"  Speedup: {efficiency_improvement['speedup']:.2f}x")
        print(f"  Throughput Improvement: {efficiency_improvement['throughput_improvement']:.2f}x")
        
        print("="*60)
