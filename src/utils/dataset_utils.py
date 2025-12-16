"""
Dataset Utility Script
Helper functions for dataset management and analysis

Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

import os
import shutil
import random
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import numpy as np
from tqdm import tqdm

from .config import DATASET_DIR, TRAIN_DIR, TEST_DIR, CLASSES


def analyze_dataset():
    """Analyze dataset distribution and characteristics"""
    print("\n" + "="*60)
    print("DATASET ANALYSIS")
    print("="*60 + "\n")
    
    stats = {
        'train': {},
        'test': {},
        'total': {}
    }
    
    # Count images per class
    for split, split_dir in [('train', TRAIN_DIR), ('test', TEST_DIR)]:
        print(f"\n{split.upper()} SET:")
        total = 0
        
        for class_name in CLASSES:
            class_dir = os.path.join(split_dir, class_name)
            if os.path.exists(class_dir):
                count = len([f for f in os.listdir(class_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                stats[split][class_name] = count
                total += count
                print(f"  {class_name}: {count} images")
            else:
                stats[split][class_name] = 0
                print(f"  {class_name}: Directory not found!")
        
        print(f"  TOTAL: {total} images")
    
    # Calculate totals
    print(f"\nTOTAL DATASET:")
    for class_name in CLASSES:
        total = stats['train'].get(class_name, 0) + stats['test'].get(class_name, 0)
        stats['total'][class_name] = total
        print(f"  {class_name}: {total} images")
    
    # Plot distribution
    plot_dataset_distribution(stats)
    
    return stats


def plot_dataset_distribution(stats):
    """Plot dataset distribution"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Train distribution
    classes = list(stats['train'].keys())
    counts = list(stats['train'].values())
    axes[0].bar(classes, counts, color='skyblue')
    axes[0].set_title('Training Set Distribution')
    axes[0].set_ylabel('Number of Images')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Test distribution
    counts = list(stats['test'].values())
    axes[1].bar(classes, counts, color='lightcoral')
    axes[1].set_title('Test Set Distribution')
    axes[1].set_ylabel('Number of Images')
    axes[1].tick_params(axis='x', rotation=45)
    
    # Total distribution
    counts = list(stats['total'].values())
    axes[2].bar(classes, counts, color='lightgreen')
    axes[2].set_title('Total Dataset Distribution')
    axes[2].set_ylabel('Number of Images')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    save_path = os.path.join('results', 'dataset_distribution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nDataset distribution plot saved to {save_path}")
    plt.close()


def analyze_image_properties():
    """Analyze image properties (dimensions, formats, etc.)"""
    print("\n" + "="*60)
    print("IMAGE PROPERTIES ANALYSIS")
    print("="*60 + "\n")
    
    dimensions = []
    formats = []
    file_sizes = []
    
    for split_dir in [TRAIN_DIR, TEST_DIR]:
        for class_name in CLASSES:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            
            for img_file in os.listdir(class_dir):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                img_path = os.path.join(class_dir, img_file)
                
                try:
                    # Get image info
                    img = Image.open(img_path)
                    dimensions.append(img.size)
                    formats.append(img.format)
                    
                    # Get file size
                    file_sizes.append(os.path.getsize(img_path) / (1024 * 1024))  # MB
                    
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
    
    # Analyze dimensions
    widths = [d[0] for d in dimensions]
    heights = [d[1] for d in dimensions]
    
    print(f"Total images analyzed: {len(dimensions)}")
    print(f"\nImage Dimensions:")
    print(f"  Width  - Min: {min(widths)}, Max: {max(widths)}, Mean: {np.mean(widths):.2f}")
    print(f"  Height - Min: {min(heights)}, Max: {max(heights)}, Mean: {np.mean(heights):.2f}")
    
    # Analyze formats
    format_counts = Counter(formats)
    print(f"\nImage Formats:")
    for fmt, count in format_counts.items():
        print(f"  {fmt}: {count} ({count/len(formats)*100:.2f}%)")
    
    # Analyze file sizes
    print(f"\nFile Sizes (MB):")
    print(f"  Min: {min(file_sizes):.2f}")
    print(f"  Max: {max(file_sizes):.2f}")
    print(f"  Mean: {np.mean(file_sizes):.2f}")
    print(f"  Median: {np.median(file_sizes):.2f}")
    
    # Plot dimension distribution
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].hist(widths, bins=30, color='skyblue', edgecolor='black')
    axes[0].set_xlabel('Width (pixels)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Image Width Distribution')
    axes[0].grid(alpha=0.3)
    
    axes[1].hist(heights, bins=30, color='lightcoral', edgecolor='black')
    axes[1].set_xlabel('Height (pixels)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Image Height Distribution')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join('results', 'image_dimensions_distribution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nImage dimensions plot saved to {save_path}")
    plt.close()


def visualize_sample_images(num_samples=3):
    """Visualize sample images from each class"""
    print("\n" + "="*60)
    print("SAMPLE IMAGES VISUALIZATION")
    print("="*60 + "\n")
    
    fig, axes = plt.subplots(len(CLASSES), num_samples, figsize=(num_samples*5, len(CLASSES)*5))
    
    for class_idx, class_name in enumerate(CLASSES):
        class_dir = os.path.join(TRAIN_DIR, class_name)
        
        if not os.path.exists(class_dir):
            print(f"Directory not found: {class_dir}")
            continue
        
        # Get random samples
        all_images = [f for f in os.listdir(class_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if len(all_images) < num_samples:
            print(f"Warning: Not enough images in {class_name}")
            samples = all_images
        else:
            samples = random.sample(all_images, num_samples)
        
        for img_idx, img_file in enumerate(samples):
            img_path = os.path.join(class_dir, img_file)
            
            try:
                img = Image.open(img_path).convert('L')  # Convert to grayscale
                
                if len(CLASSES) == 1:
                    ax = axes[img_idx]
                else:
                    ax = axes[class_idx, img_idx]
                
                ax.imshow(img, cmap='gray')
                ax.axis('off')
                
                if img_idx == 0:
                    ax.set_title(f'{class_name}\n{img.size[0]}x{img.size[1]}', 
                               fontsize=12, fontweight='bold')
                else:
                    ax.set_title(f'{img.size[0]}x{img.size[1]}', fontsize=10)
            
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    
    plt.tight_layout()
    
    save_path = os.path.join('results', 'sample_images.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSample images saved to {save_path}")
    plt.close()


def check_dataset_integrity():
    """Check for corrupted or invalid images"""
    print("\n" + "="*60)
    print("DATASET INTEGRITY CHECK")
    print("="*60 + "\n")
    
    corrupted = []
    invalid_format = []
    
    for split_dir in [TRAIN_DIR, TEST_DIR]:
        for class_name in CLASSES:
            class_dir = os.path.join(split_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: Directory not found - {class_dir}")
                continue
            
            for img_file in tqdm(os.listdir(class_dir), desc=f"Checking {class_name}"):
                img_path = os.path.join(class_dir, img_file)
                
                # Check file extension
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    invalid_format.append(img_path)
                    continue
                
                # Try to open image
                try:
                    img = Image.open(img_path)
                    img.verify()  # Verify integrity
                except Exception as e:
                    corrupted.append((img_path, str(e)))
    
    # Report results
    print(f"\nIntegrity Check Results:")
    print(f"  Invalid format: {len(invalid_format)} files")
    print(f"  Corrupted: {len(corrupted)} files")
    
    if invalid_format:
        print(f"\nInvalid format files:")
        for path in invalid_format[:10]:  # Show first 10
            print(f"  - {path}")
        if len(invalid_format) > 10:
            print(f"  ... and {len(invalid_format) - 10} more")
    
    if corrupted:
        print(f"\nCorrupted files:")
        for path, error in corrupted[:10]:  # Show first 10
            print(f"  - {path}: {error}")
        if len(corrupted) > 10:
            print(f"  ... and {len(corrupted) - 10} more")
    
    if not invalid_format and not corrupted:
        print("\n✓ All images are valid!")
    
    return invalid_format, corrupted


def generate_dataset_report():
    """Generate comprehensive dataset report"""
    print("\n" + "="*70)
    print("GENERATING COMPREHENSIVE DATASET REPORT")
    print("="*70 + "\n")
    
    # Run all analyses
    stats = analyze_dataset()
    analyze_image_properties()
    visualize_sample_images(num_samples=3)
    invalid, corrupted = check_dataset_integrity()
    
    # Save report to text file
    report_path = os.path.join('results', 'dataset_report.txt')
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("CHEST X-RAY DATASET ANALYSIS REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write("Dataset Distribution:\n")
        f.write("-" * 50 + "\n")
        for split in ['train', 'test', 'total']:
            f.write(f"\n{split.upper()}:\n")
            for class_name, count in stats[split].items():
                f.write(f"  {class_name}: {count}\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("\nIntegrity Check:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Invalid format files: {len(invalid)}\n")
        f.write(f"Corrupted files: {len(corrupted)}\n")
        
        if not invalid and not corrupted:
            f.write("\n✓ All images are valid!\n")
    
    print(f"\nDataset report saved to {report_path}")
    print("\n" + "="*70)
    print("DATASET ANALYSIS COMPLETE")
    print("="*70 + "\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == 'analyze':
            analyze_dataset()
        elif command == 'properties':
            analyze_image_properties()
        elif command == 'samples':
            visualize_sample_images()
        elif command == 'integrity':
            check_dataset_integrity()
        elif command == 'report':
            generate_dataset_report()
        else:
            print(f"Unknown command: {command}")
            print("Available commands: analyze, properties, samples, integrity, report")
    else:
        # Run full report by default
        generate_dataset_report()
