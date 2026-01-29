"""Interactive demo for knowledge distillation using Streamlit."""

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.distillation import ModelFactory, DistillationLoss
from src.data.dataset import DataModule
from src.utils.device import get_device, set_seed
from src.utils.config import Config


def load_models(config_path: str, checkpoint_path: str):
    """Load teacher and student models from checkpoint."""
    config = Config(config_path)
    device = get_device()
    
    # Create models
    teacher_model = ModelFactory.create_model(
        model_name=config.get('model.teacher.name'),
        num_classes=config.get('model.teacher.num_classes'),
        pretrained=config.get('model.teacher.pretrained')
    )
    
    student_model = ModelFactory.create_model(
        model_name=config.get('model.student.name'),
        num_classes=config.get('model.student.num_classes'),
        pretrained=config.get('model.student.pretrained')
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
    student_model.load_state_dict(checkpoint['student_model_state_dict'])
    
    teacher_model.eval()
    student_model.eval()
    
    return teacher_model, student_model, config


def predict_and_visualize(model, image, class_names, model_name):
    """Make prediction and visualize results."""
    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Show image
    image_np = image[0].cpu().numpy().transpose(1, 2, 0)
    image_np = (image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
    image_np = np.clip(image_np, 0, 1)
    
    ax1.imshow(image_np)
    ax1.set_title(f'{model_name} Prediction')
    ax1.axis('off')
    
    # Show confidence scores
    probs = probabilities[0].cpu().numpy()
    top5_indices = np.argsort(probs)[-5:][::-1]
    top5_probs = probs[top5_indices]
    top5_classes = [class_names[i] for i in top5_indices]
    
    bars = ax2.barh(range(len(top5_classes)), top5_probs)
    ax2.set_yticks(range(len(top5_classes)))
    ax2.set_yticklabels(top5_classes)
    ax2.set_xlabel('Confidence')
    ax2.set_title(f'Top-5 Predictions\nPredicted: {class_names[predicted_class]} ({confidence:.3f})')
    
    # Color the highest confidence bar differently
    bars[0].set_color('red')
    
    plt.tight_layout()
    return fig, predicted_class, confidence


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Knowledge Distillation Demo",
        page_icon="🧠",
        layout="wide"
    )
    
    st.title("🧠 Knowledge Distillation Demo")
    st.markdown("Compare teacher and student model predictions on CIFAR-10")
    
    # Sidebar for configuration
    st.sidebar.header("Configuration")
    
    # Model selection
    config_options = {
        "Default (ResNet50 → ResNet18)": "configs/default.yaml",
        "Advanced (EfficientNet → MobileNet)": "configs/advanced.yaml"
    }
    
    selected_config = st.sidebar.selectbox(
        "Select Configuration",
        list(config_options.keys())
    )
    config_path = config_options[selected_config]
    
    # Checkpoint selection
    checkpoint_dir = Path("checkpoints")
    if checkpoint_dir.exists():
        checkpoint_files = list(checkpoint_dir.glob("*.pth"))
        if checkpoint_files:
            checkpoint_options = {f.name: str(f) for f in checkpoint_files}
            selected_checkpoint = st.sidebar.selectbox(
                "Select Checkpoint",
                list(checkpoint_options.keys())
            )
            checkpoint_path = checkpoint_options[selected_checkpoint]
        else:
            st.sidebar.error("No checkpoints found. Please train a model first.")
            return
    else:
        st.sidebar.error("Checkpoints directory not found. Please train a model first.")
        return
    
    # Load models
    try:
        with st.spinner("Loading models..."):
            teacher_model, student_model, config = load_models(config_path, checkpoint_path)
            device = get_device()
            teacher_model = teacher_model.to(device)
            student_model = student_model.to(device)
        
        st.sidebar.success("Models loaded successfully!")
        
        # Model information
        st.sidebar.header("Model Information")
        st.sidebar.write(f"**Teacher:** {config.get('model.teacher.name')}")
        st.sidebar.write(f"**Student:** {config.get('model.student.name')}")
        st.sidebar.write(f"**Device:** {device}")
        
        # Load class names
        class_names = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Teacher Model")
        
        # Load a sample image
        if st.button("Load Random Sample"):
            # Create a random sample for demo
            set_seed(42)
            random_image = torch.randn(1, 3, 224, 224)
            random_image = random_image.to(device)
            
            # Make prediction
            fig, pred_class, confidence = predict_and_visualize(
                teacher_model, random_image, class_names, "Teacher"
            )
            st.pyplot(fig)
            
            st.write(f"**Prediction:** {class_names[pred_class]}")
            st.write(f"**Confidence:** {confidence:.3f}")
    
    with col2:
        st.header("Student Model")
        
        if st.button("Load Random Sample", key="student"):
            # Create a random sample for demo
            set_seed(42)
            random_image = torch.randn(1, 3, 224, 224)
            random_image = random_image.to(device)
            
            # Make prediction
            fig, pred_class, confidence = predict_and_visualize(
                student_model, random_image, class_names, "Student"
            )
            st.pyplot(fig)
            
            st.write(f"**Prediction:** {class_names[pred_class]}")
            st.write(f"**Confidence:** {confidence:.3f}")
    
    # Model comparison
    st.header("Model Comparison")
    
    if st.button("Compare Models"):
        # Create a batch of random samples
        set_seed(42)
        batch_size = 10
        random_images = torch.randn(batch_size, 3, 224, 224)
        random_images = random_images.to(device)
        
        # Get predictions from both models
        with torch.no_grad():
            teacher_outputs = teacher_model(random_images)
            student_outputs = student_model(random_images)
            
            teacher_probs = F.softmax(teacher_outputs, dim=1)
            student_probs = F.softmax(student_outputs, dim=1)
            
            teacher_preds = torch.argmax(teacher_probs, dim=1)
            student_preds = torch.argmax(student_probs, dim=1)
        
        # Calculate agreement
        agreement = (teacher_preds == student_preds).float().mean().item()
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Agreement visualization
        agreement_data = (teacher_preds == student_preds).cpu().numpy()
        ax1.bar(['Disagree', 'Agree'], [1-agreement, agreement])
        ax1.set_title(f'Prediction Agreement: {agreement:.2%}')
        ax1.set_ylabel('Proportion')
        
        # Confidence comparison
        teacher_conf = teacher_probs.max(dim=1)[0].cpu().numpy()
        student_conf = student_probs.max(dim=1)[0].cpu().numpy()
        
        ax2.scatter(teacher_conf, student_conf, alpha=0.7)
        ax2.plot([0, 1], [0, 1], 'r--', alpha=0.5)
        ax2.set_xlabel('Teacher Confidence')
        ax2.set_ylabel('Student Confidence')
        ax2.set_title('Confidence Comparison')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Display statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Agreement Rate", f"{agreement:.2%}")
        with col2:
            st.metric("Avg Teacher Confidence", f"{teacher_conf.mean():.3f}")
        with col3:
            st.metric("Avg Student Confidence", f"{student_conf.mean():.3f}")
    
    # Training history visualization
    st.header("Training History")
    
    history_path = Path("checkpoints/training_history.json")
    if history_path.exists():
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        # Create training curves
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss curves
        ax1.plot(epochs, history['train_loss'], label='Train Loss')
        ax1.plot(epochs, history['val_loss'], label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curves
        ax2.plot(epochs, history['train_acc'], label='Train Accuracy')
        ax2.plot(epochs, history['val_acc'], label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        # Distillation loss
        ax3.plot(epochs, history['distill_loss'], label='Distillation Loss')
        ax3.plot(epochs, history['task_loss'], label='Task Loss')
        ax3.set_title('Distillation and Task Loss')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss')
        ax3.legend()
        ax3.grid(True)
        
        # Learning rate (if available)
        if 'learning_rate' in history:
            ax4.plot(epochs, history['learning_rate'])
            ax4.set_title('Learning Rate Schedule')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Learning Rate')
            ax4.grid(True)
        else:
            ax4.text(0.5, 0.5, 'Learning rate data not available', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Learning Rate Schedule')
        
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Training history not found. Please train a model first.")
    
    # Evaluation results
    st.header("Evaluation Results")
    
    results_path = Path("checkpoints/evaluation_results.json")
    if results_path.exists():
        with open(results_path, 'r') as f:
            results = json.load(f)
        
        # Display metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Teacher Model")
            teacher_metrics = results['teacher']
            st.metric("Accuracy", f"{teacher_metrics['accuracy']:.4f}")
            st.metric("Top-5 Accuracy", f"{teacher_metrics['top5_accuracy']:.4f}")
            st.metric("F1-Score", f"{teacher_metrics['f1_score']:.4f}")
            st.metric("Inference Time", f"{teacher_metrics['inference_time_per_sample']*1000:.2f} ms")
        
        with col2:
            st.subheader("Student Model")
            student_metrics = results['student']
            st.metric("Accuracy", f"{student_metrics['accuracy']:.4f}")
            st.metric("Top-5 Accuracy", f"{student_metrics['top5_accuracy']:.4f}")
            st.metric("F1-Score", f"{student_metrics['f1_score']:.4f}")
            st.metric("Inference Time", f"{student_metrics['inference_time_per_sample']*1000:.2f} ms")
        
        # Performance gap
        st.subheader("Performance Gap")
        performance_gap = results['performance_gap']
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Accuracy Gap", f"{performance_gap['accuracy_gap']:.4f}")
        with col2:
            st.metric("Top-5 Accuracy Gap", f"{performance_gap['top5_accuracy_gap']:.4f}")
        with col3:
            st.metric("F1-Score Gap", f"{performance_gap['f1_gap']:.4f}")
        
        # Efficiency improvement
        st.subheader("Efficiency Improvement")
        efficiency = results['efficiency_improvement']
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Speedup", f"{efficiency['speedup']:.2f}x")
        with col2:
            st.metric("Throughput Improvement", f"{efficiency['throughput_improvement']:.2f}x")
    else:
        st.info("Evaluation results not found. Please evaluate a model first.")


if __name__ == "__main__":
    main()
