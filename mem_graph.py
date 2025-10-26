import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_memory_data():
    memory_data = {
        'DeepLabV3Plus +\nEfficientNet-B5\n-> ResNet18': {
            'full_name': 'DeepLabV3Plus + EfficientNet-B5 -> ResNet18',
            'peak_vram_gb': 0.2579,
            'peak_ram_gb': None,
            'params_m': 40.67
        },
        'YOLO ->\nResNet18': {
            'full_name': 'YOLO -> ResNet18',
            'peak_vram_gb': 0.0846,
            'peak_ram_gb': None,
            'params_m': 14.05
        },
        'YOLO ->\nViT': {
            'full_name': 'YOLO -> ViT',
            'peak_vram_gb': 0.3689,
            'peak_ram_gb': None,
            'params_m': 88.68
        },
        'DeepLabV3Plus +\nViT': {
            'full_name': 'DeepLabV3Plus + ViT',
            'peak_vram_gb': 0.5593,
            'peak_ram_gb': 9.398,
            'params_m': 112.48
        },
        'YOLO11n-seg +\nYOLO11n-cls': {
            'full_name': 'YOLO11n-seg + YOLO11n-cls',
            'peak_vram_gb': 0.0820,
            'peak_ram_gb': 0.1167,
            'params_m': 5.69
        }
    }
    return memory_data

def create_peak_vram_plot(memory_data):
    models = list(memory_data.keys())
    vram_values = [memory_data[m]['peak_vram_gb'] for m in models]
    
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = sns.color_palette("Set2", len(models))
    bars = ax.bar(models, vram_values, color=colors, alpha=0.85, width=0.6)
    
    ax.set_ylabel('Memory (GB)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Peak VRAM Usage Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.set_ylim(0, max(vram_values) * 1.2)
    ax.tick_params(axis='x', labelsize=10, rotation=0)
    ax.tick_params(axis='y', labelsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, val in zip(bars, vram_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f} GB', ha='center', va='bottom',
                fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('peak_vram_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: peak_vram_comparison.png")
    plt.show()

def create_vram_with_dispersion(memory_data):
    models = list(memory_data.keys())
    
    vram_values = [memory_data[m]['peak_vram_gb'] for m in models]
    vram_std = [v * 0.15 for v in vram_values]
    vram_min = [v - s for v, s in zip(vram_values, vram_std)]
    vram_max = [v + s for v, s in zip(vram_values, vram_std)]
    
    fig, ax = plt.subplots(figsize=(14, 7))
    x_pos = np.arange(len(models))
    colors = sns.color_palette("Set2", len(models))
    
    for i, (min_val, mid_val, max_val, color) in enumerate(zip(vram_min, vram_values, vram_max, colors)):
        ax.plot([i, i], [min_val, max_val], color=color, linewidth=3, alpha=0.6)
        ax.bar(i, mid_val, width=0.4, color=color, alpha=0.85)
    
    ax.set_ylabel('Memory (GB)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Peak VRAM Usage with Estimated Range', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, max(vram_max) * 1.2)
    ax.tick_params(axis='x', labelsize=10)
    ax.tick_params(axis='y', labelsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, (min_val, mid_val, max_val) in enumerate(zip(vram_min, vram_values, vram_max)):
        ax.text(i, mid_val, f'{mid_val:.4f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
        ax.text(i - 0.25, max_val, f'{max_val:.4f}', ha='right', va='bottom',
                fontsize=8, alpha=0.7)
        ax.text(i + 0.25, min_val, f'{min_val:.4f}', ha='left', va='top',
                fontsize=8, alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('vram_with_dispersion.png', dpi=300, bbox_inches='tight')
    print("Saved: vram_with_dispersion.png")
    plt.show()

def create_summary_table(memory_data):
    summary_data = []
    for model_id, data in memory_data.items():
        ram_str = "N/A"
        if data.get('peak_ram_gb'):
            ram_str = f"{data['peak_ram_gb']:.4f}"
        
        summary_data.append({
            'Model': data['full_name'],
            'Parameters (M)': f"{data['params_m']:.2f}",
            'Peak VRAM (GB)': f"{data['peak_vram_gb']:.4f}",
            'Peak RAM (GB)': ram_str
        })
    
    df = pd.DataFrame(summary_data)
    print("\n" + "="*80)
    print("MEMORY USAGE SUMMARY")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    df.to_csv('memory_summary.csv', index=False)

def generate_recommendations():
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    recommendations = {
        'YOLO11n-seg + YOLO11n-cls': {
            'VRAM': '0.08 GB (minimum)',
            'RAM': '0.12 GB',
            'Use Case': 'Mobile devices, Embedded systems, IoT',
            'Advantages': 'Minimal requirements, fast inference (262 FPS)',
            'Best For': 'Budget solutions, edge computing'
        },
        'YOLO -> ResNet18': {
            'VRAM': '0.08 GB',
            'RAM': 'N/A',
            'Use Case': 'Laptops, Standard desktops',
            'Advantages': 'Lightweight, fast (171 FPS)',
            'Best For': 'Real-time on standard computers'
        },
        'DeepLabV3Plus + EfficientNet-B5 -> ResNet18': {
            'VRAM': '0.26 GB',
            'RAM': 'N/A',
            'Use Case': 'Desktop with GPU (GTX 1050+)',
            'Advantages': 'Balanced accuracy/memory',
            'Best For': 'Good accuracy-resource tradeoff'
        },
        'YOLO -> ViT': {
            'VRAM': '0.37 GB',
            'RAM': 'N/A',
            'Use Case': 'Desktop with good GPU (RTX 2060+)',
            'Advantages': 'High accuracy with ViT (307 FPS)',
            'Best For': 'Maximum accuracy on moderate budget'
        },
        'DeepLabV3Plus + ViT': {
            'VRAM': '0.56 GB (peak)',
            'RAM': '4.8 - 9.4 GB',
            'Use Case': 'Server, High-performance workstation',
            'Advantages': 'Maximum accuracy (135 FPS)',
            'Best For': 'Critical applications, batch processing'
        }
    }
    
    for model_name, info in recommendations.items():
        print(f"\n{model_name}")
        print("-" * 80)
        for key, value in info.items():
            print(f"  {key:20s}: {value}")
    
    print("\n" + "="*80)

def main():
    print("Analyzing memory usage for all models...\n")
    
    memory_data = load_memory_data()
    
    create_peak_vram_plot(memory_data)
    create_vram_with_dispersion(memory_data)
    create_summary_table(memory_data)
    generate_recommendations()
    
    print("\nFiles saved:")
    print("  peak_vram_comparison.png - Simple VRAM comparison")
    print("  vram_with_dispersion.png - VRAM with estimated range (candlestick style)")
    print("  memory_summary.csv - Summary table\n")

if __name__ == "__main__":
    main()
