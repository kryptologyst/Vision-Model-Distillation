"""Main training script for knowledge distillation."""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset import DataModule
from src.train.trainer import DistillationTrainer
from src.eval.evaluator import ModelEvaluator
from src.utils.config import Config
from src.utils.device import set_seed, get_device


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Knowledge Distillation Training')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Path to data directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                       help='Path to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Path to log directory')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='Learning rate')
    parser.add_argument('--teacher_model', type=str, default=None,
                       help='Teacher model name')
    parser.add_argument('--student_model', type=str, default=None,
                       help='Student model name')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Dataset name')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--eval_only', action='store_true',
                       help='Only evaluate, do not train')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config(args.config)
    
    # Override config with command line arguments
    if args.data_dir:
        config.set('data.data_dir', args.data_dir)
    if args.save_dir:
        config.set('logging.save_dir', args.save_dir)
    if args.log_dir:
        config.set('logging.log_dir', args.log_dir)
    if args.epochs:
        config.set('training.epochs', args.epochs)
    if args.batch_size:
        config.set('data.batch_size', args.batch_size)
    if args.learning_rate:
        config.set('training.learning_rate', args.learning_rate)
    if args.teacher_model:
        config.set('model.teacher.name', args.teacher_model)
    if args.student_model:
        config.set('model.student.name', args.student_model)
    if args.dataset:
        config.set('data.dataset', args.dataset)
    
    # Set random seed
    set_seed(args.seed)
    
    # Print configuration
    print("Configuration:")
    print(f"  Dataset: {config.get('data.dataset')}")
    print(f"  Teacher Model: {config.get('model.teacher.name')}")
    print(f"  Student Model: {config.get('model.student.name')}")
    print(f"  Batch Size: {config.get('data.batch_size')}")
    print(f"  Learning Rate: {config.get('training.learning_rate')}")
    print(f"  Epochs: {config.get('training.epochs')}")
    print(f"  Device: {get_device()}")
    print(f"  Seed: {args.seed}")
    
    # Setup data
    print("\nSetting up data...")
    data_module = DataModule(config.get('data'))
    train_loader, val_loader, test_loader = data_module.get_dataloaders()
    class_names = data_module.get_class_names()
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Number of classes: {len(class_names)}")
    
    # Setup trainer
    print("\nSetting up trainer...")
    trainer = DistillationTrainer(config)
    trainer.setup_models()
    trainer.setup_training()
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    if not args.eval_only:
        # Train the model
        print("\nStarting training...")
        training_history = trainer.train(train_loader, val_loader)
        
        # Save training history
        import json
        history_path = Path(config.get('logging.save_dir')) / 'training_history.json'
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, 'w') as f:
            json.dump(training_history, f, indent=2)
    
    # Evaluate models
    print("\nEvaluating models...")
    evaluator = ModelEvaluator(config.get('evaluation'))
    
    # Load best model if available
    best_checkpoint_path = Path(config.get('logging.save_dir')) / 'best_model.pth'
    if best_checkpoint_path.exists():
        print("Loading best model for evaluation...")
        trainer.load_checkpoint(best_checkpoint_path)
    
    # Compare teacher and student
    results = evaluator.compare_models(
        trainer.teacher_model,
        trainer.student_model,
        test_loader,
        class_names
    )
    
    # Print evaluation summary
    evaluator.print_evaluation_summary(results)
    
    # Save evaluation results
    results_path = Path(config.get('logging.save_dir')) / 'evaluation_results.json'
    evaluator.save_evaluation_results(results, results_path)
    
    # Save configuration
    config_path = Path(config.get('logging.save_dir')) / 'config.yaml'
    config.save_config(config_path)
    
    print(f"\nTraining completed! Results saved to {config.get('logging.save_dir')}")


if __name__ == '__main__':
    main()
