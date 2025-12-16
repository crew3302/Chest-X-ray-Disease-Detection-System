"""
Latest Optimized Training Script for Deep Learning Models
Trains models with multithreading, mixed precision, and best practices
Features: OneCycleLR, gradient accumulation, enhanced augmentation
"""

import os
import sys
import time
from scripts.train_deep_learning import train_deep_learning_model, load_dataset_paths, generate_gradcam_examples, compare_models
from src.utils.config import *


def main():
    print("\n" + "="*80)
    print(" OPTIMIZED DEEP LEARNING MODEL TRAINING ")
    print(" Training with multithreading and accuracy optimizations")
    print("="*80 + "\n")

    print("Advanced Features Enabled:")
    print("  ✓ Multithreaded data loading (6 workers) for parallel processing")
    print("  ✓ Persistent workers for faster epoch transitions")
    print("  ✓ Batch prefetching for continuous GPU utilization")
    print("  ✓ Optimized batch size (32) for accuracy")
    print("  ✓ Gradient accumulation for effective larger batch")
    print("  ✓ Mixed precision training (AMP) on GPU")
    print("  ✓ Pin memory for faster CPU-to-GPU transfers")
    print("  ✓ Enhanced data augmentation for better generalization")
    print("  ✓ Early stopping with patience for optimal convergence")
    print("  ✓ OneCycleLR scheduler for best learning rate")
    print("  ✓ Gradient clipping for training stability")
    print("\n" + "="*80 + "\n")

    # Models to train
    # ['densenet121', 'resnet50', 'lightweight_cnn']
    models_to_train = DEEP_LEARNING_MODELS

    training_results = {}
    total_start_time = time.time()

    # Train each model
    for idx, model_name in enumerate(models_to_train, 1):
        print(f"\n{'#'*80}")
        print(
            f"# TRAINING MODEL {idx}/{len(models_to_train)}: {model_name.upper()}")
        print(f"{'#'*80}\n")

        model_start_time = time.time()

        try:
            # Train the model
            trained_model, metrics = train_deep_learning_model(
                model_name=model_name,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY
            )

            model_end_time = time.time()
            training_time = model_end_time - model_start_time

            training_results[model_name] = {
                'metrics': metrics,
                'training_time': training_time,
                'success': True
            }

            print(f"\n✓ {model_name.upper()} training completed successfully!")
            print(f"  Training time: {training_time/60:.2f} minutes")
            print(f"  Best accuracy: {metrics['best_val_acc']:.2f}%")

            # Generate Grad-CAM examples
            print(f"\nGenerating Grad-CAM visualizations for {model_name}...")
            test_paths, _ = load_dataset_paths(TEST_DIR, CLASSES)
            if test_paths:
                generate_gradcam_examples(
                    trained_model, test_paths, num_examples=5)

        except Exception as e:
            print(f"\n✗ Error training {model_name}: {str(e)}")
            training_results[model_name] = {
                'success': False,
                'error': str(e)
            }
            continue

    total_end_time = time.time()
    total_time = total_end_time - total_start_time

    # Summary
    print("\n" + "="*80)
    print(" TRAINING SUMMARY ")
    print("="*80 + "\n")

    successful_models = [
        m for m, r in training_results.items() if r.get('success', False)]
    failed_models = [m for m, r in training_results.items()
                     if not r.get('success', False)]

    print(
        f"Total training time: {total_time/60:.2f} minutes ({total_time/3600:.2f} hours)")
    print(
        f"Successfully trained: {len(successful_models)}/{len(models_to_train)} models\n")

    if successful_models:
        print("Successful Models:")
        for model_name in successful_models:
            result = training_results[model_name]
            metrics = result['metrics']
            print(f"  ✓ {model_name.upper()}:")
            print(f"      Accuracy: {metrics['accuracy']:.4f}")
            print(f"      F1-Score: {metrics['f1_score']:.4f}")
            print(
                f"      Training time: {result['training_time']/60:.2f} minutes")

    if failed_models:
        print("\nFailed Models:")
        for model_name in failed_models:
            result = training_results[model_name]
            print(
                f"  ✗ {model_name.upper()}: {result.get('error', 'Unknown error')}")

    # Compare models
    if len(successful_models) > 1:
        print("\n" + "="*80)
        print(" COMPARING MODELS ")
        print("="*80 + "\n")
        compare_models()

    print("\n" + "="*80)
    print(" ALL TRAINING COMPLETE ")
    print("="*80 + "\n")

    print("Next steps:")
    print("  1. Check training plots in 'results/' folder")
    print("  2. Review Grad-CAM visualizations in 'results/' folder")
    print("  3. Run the web application: python run.py")
    print("  4. Test models at http://127.0.0.1:5000")
    print()


if __name__ == "__main__":
    main()
