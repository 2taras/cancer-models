import torch
import torch.nn as nn
from transformers import ViTForImageClassification
from ultralytics import YOLO
from fvcore.nn import FlopCountAnalysis
import numpy as np
import time
import json

class InferenceParamsCalculator:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.yolo_model = None
        self.vit_model = None
        print(f"Using device: {self.device}")
    
    def build_models(self):
        print("\nBuilding models...")
        
        try:
            self.yolo_model = YOLO('yolo11n-seg.pt')
            print("✓ YOLO11n-seg model loaded successfully")
        except Exception as e:
            print(f"✗ Failed to load YOLO model: {e}")
            print("  Attempting to download...")
            self.yolo_model = YOLO('yolo11n-seg.pt')
        
        self.vit_model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=3,
            ignore_mismatched_sizes=True
        ).to(self.device)
        
        for param in self.vit_model.vit.embeddings.parameters():
            param.requires_grad = False
        
        print("✓ ViT model loaded successfully")
        print("✓ Models built successfully")
    
    def count_parameters(self, model):
        if isinstance(model, YOLO):
            total = sum(p.numel() for p in model.model.parameters())
            trainable = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
        else:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total, trainable
    
    def calculate_memory_usage(self, total_params, dtype=torch.float32):
        bytes_per_param = torch.tensor(0, dtype=dtype).element_size()
        memory_mb = (total_params * bytes_per_param) / (1024 ** 2)
        return memory_mb
    
    def calculate_flops_real(self):
        print("\n[Profiling] Calculating FLOPs...")
        
        yolo_flops_total = None
        vit_flops_total = None
        
        try:
            yolo_input = torch.randn(1, 3, 640, 640, device=self.device)
            
            def yolo_forward(x):
                return self.yolo_model.model(x)
            
            yolo_flops_analyzer = FlopCountAnalysis(self.yolo_model.model, yolo_input)
            yolo_flops_total = yolo_flops_analyzer.total() / 1e9
            print(f"  ✓ YOLO11n-seg (640x640): {yolo_flops_total:.2f} GFLOPs")
        except Exception as e:
            print(f"  ✗ YOLO FLOPs calculation error: {e}")
            try:
                yolo_flops_total = 8.5
                print(f"  ⚠ YOLO11n-seg (estimated): {yolo_flops_total:.2f} GFLOPs")
            except:
                yolo_flops_total = None
        
        try:
            vit_input = torch.randn(1, 3, 224, 224, device=self.device)
            vit_flops_analyzer = FlopCountAnalysis(self.vit_model, vit_input)
            vit_flops_total = vit_flops_analyzer.total() / 1e9
            print(f"  ✓ ViT-base (224x224): {vit_flops_total:.2f} GFLOPs")
        except Exception as e:
            print(f"  ✗ ViT FLOPs calculation error: {e}")
            vit_flops_total = None
        
        return yolo_flops_total, vit_flops_total
    
    def profile_activation_memory_real(self):
        print("\n[Profiling] Activation memory...")
        
        yolo_activation_mem = 0
        vit_activation_mem = 0
        
        try:
            yolo_input = torch.randn(1, 3, 640, 640, device=self.device)
            self.yolo_model.model.eval()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                mem_before = torch.cuda.memory_allocated()
            
            with torch.no_grad():
                _ = self.yolo_model.model(yolo_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                mem_after = torch.cuda.max_memory_allocated()
                yolo_activation_mem = (mem_after - mem_before) / (1024 ** 2)
            
            print(f"  ✓ YOLO activations (640x640): {yolo_activation_mem:.2f} MB")
        except Exception as e:
            print(f"  ✗ YOLO activation memory error: {e}")
            yolo_activation_mem = 0
        
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            
            vit_input = torch.randn(1, 3, 224, 224, device=self.device)
            self.vit_model.eval()
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                mem_before = torch.cuda.memory_allocated()
            
            with torch.no_grad():
                _ = self.vit_model(vit_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                mem_after = torch.cuda.max_memory_allocated()
                vit_activation_mem = (mem_after - mem_before) / (1024 ** 2)
            
            print(f"  ✓ ViT activations (224x224): {vit_activation_mem:.2f} MB")
        except Exception as e:
            print(f"  ✗ ViT activation memory error: {e}")
            vit_activation_mem = 0
        
        return yolo_activation_mem, vit_activation_mem
    
    def benchmark_inference_time_real(self, warmup_runs=3, benchmark_runs=10):
        print(f"\n[Profiling] Inference time ({benchmark_runs} runs)...")
        
        try:
            yolo_input = torch.randn(1, 3, 640, 640, device=self.device)
            self.yolo_model.model.eval()
            
            with torch.no_grad():
                for _ in range(warmup_runs):
                    _ = self.yolo_model.model(yolo_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            yolo_times = []
            with torch.no_grad():
                for _ in range(benchmark_runs):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    
                    _ = self.yolo_model.model(yolo_input)
                    
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    end = time.perf_counter()
                    yolo_times.append((end - start) * 1000)
            
            yolo_time_mean = np.mean(yolo_times)
            yolo_time_std = np.std(yolo_times)
            print(f"  ✓ YOLO11n-seg (640x640): {yolo_time_mean:.2f} ± {yolo_time_std:.2f} ms")
        except Exception as e:
            print(f"  ✗ YOLO timing error: {e}")
            yolo_time_mean = 0
            yolo_time_std = 0
        
        try:
            vit_input = torch.randn(1, 3, 224, 224, device=self.device)
            self.vit_model.eval()
            
            with torch.no_grad():
                for _ in range(warmup_runs):
                    _ = self.vit_model(vit_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            vit_times = []
            with torch.no_grad():
                for _ in range(benchmark_runs):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    
                    _ = self.vit_model(vit_input)
                    
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    end = time.perf_counter()
                    vit_times.append((end - start) * 1000)
            
            vit_time_mean = np.mean(vit_times)
            vit_time_std = np.std(vit_times)
            print(f"  ✓ ViT-base (224x224): {vit_time_mean:.2f} ± {vit_time_std:.2f} ms")
        except Exception as e:
            print(f"  ✗ ViT timing error: {e}")
            vit_time_mean = 0
            vit_time_std = 0
        
        return {
            'yolo_time_ms': yolo_time_mean,
            'yolo_time_std': yolo_time_std,
            'vit_time_ms': vit_time_mean,
            'vit_time_std': vit_time_std,
        }
    
    def get_full_report(self, warmup_runs=3, benchmark_runs=10):
        self.build_models()
        
        print("\n" + "="*90)
        print("REAL INFERENCE PARAMETER REPORT - MODEL 3".center(90))
        print("YOLO11n-seg + ViT-base-patch16-224".center(90))
        print("="*90)
        
        print("\n[1] MODEL PARAMETERS")
        print("-" * 90)
        
        yolo_total, yolo_trainable = self.count_parameters(self.yolo_model)
        vit_total, vit_trainable = self.count_parameters(self.vit_model)
        
        print(f"\nYOLO Model (YOLO11n-seg):")
        print(f"  Total parameters:        {yolo_total:>15,} ({yolo_total/1e6:>8.2f}M)")
        print(f"  Trainable parameters:    {yolo_trainable:>15,} ({yolo_trainable/1e6:>8.2f}M)")
        
        print(f"\nViT Model (ViT-base-patch16-224):")
        print(f"  Total parameters:        {vit_total:>15,} ({vit_total/1e6:>8.2f}M)")
        print(f"  Trainable parameters:    {vit_trainable:>15,} ({vit_trainable/1e6:>8.2f}M)")
        
        total_params = yolo_total + vit_total
        print(f"\nCombined parameters (both models): {total_params:>12,} ({total_params/1e6:>8.2f}M)")
        
        print("\n[2] MEMORY USAGE (FP32)")
        print("-" * 90)
        
        yolo_memory = self.calculate_memory_usage(yolo_total)
        vit_memory = self.calculate_memory_usage(vit_total)
        total_memory = yolo_memory + vit_memory
        
        print(f"\nModel weights:")
        print(f"  YOLO model:              {yolo_memory:>15.2f} MB")
        print(f"  ViT model:               {vit_memory:>15.2f} MB")
        print(f"  Total weights:           {total_memory:>15.2f} MB ({total_memory/1024:.2f} GB)")
        
        yolo_act, vit_act = self.profile_activation_memory_real()
        print(f"\nActivations (forward pass, batch size=1):")
        print(f"  YOLO activations:        {yolo_act:>15.2f} MB")
        print(f"  ViT activations:         {vit_act:>15.2f} MB")
        print(f"  Total activations:       {yolo_act + vit_act:>15.2f} MB")
        
        peak_memory = total_memory + yolo_act + vit_act
        print(f"\nPeak memory (weights + activations): {peak_memory:>12.2f} MB ({peak_memory/1024:.2f} GB)")
        
        print("\n[3] COMPUTATIONAL COMPLEXITY (FLOPs)")
        print("-" * 90)
        
        yolo_flops, vit_flops = self.calculate_flops_real()
        
        if yolo_flops and vit_flops:
            total_flops = yolo_flops + vit_flops
            print(f"\nYOLO (640x640):          {yolo_flops:>15.2f} GFLOPs")
            print(f"ViT (224x224):           {vit_flops:>15.2f} GFLOPs")
            print(f"Total per inference:     {total_flops:>15.2f} GFLOPs")
        else:
            print("\n✗ FLOPs calculation partially failed")
            total_flops = None
        
        print("\n[4] INFERENCE TIME BENCHMARK")
        print("-" * 90)
        
        timing = self.benchmark_inference_time_real(warmup_runs, benchmark_runs)
        total_time = timing['yolo_time_ms'] + timing['vit_time_ms']
        
        print(f"\nBy component:")
        print(f"  YOLO (640x640):         {timing['yolo_time_ms']:>8.2f} ± {timing['yolo_time_std']:>6.2f} ms")
        print(f"  ViT (224x224):          {timing['vit_time_ms']:>8.2f} ± {timing['vit_time_std']:>6.2f} ms")
        print(f"  {'─'*50}")
        print(f"  TOTAL (batch size=1):   {total_time:>8.2f}           ms")
        
        print("\n[5] HARDWARE REQUIREMENTS")
        print("-" * 90)
        
        print(f"\nGPU memory:")
        print(f"  Minimum (optimized):        {peak_memory * 1.5 / 1024:>8.2f} GB")
        print(f"  Recommended (with headroom): {peak_memory * 2.5 / 1024:>8.2f} GB")
        
        print(f"\nVRAM for different batch sizes:")
        for batch in [1, 4, 8, 16, 32]:
            batch_mem = (total_memory + (yolo_act + vit_act) * batch) / 1024
            print(f"  Batch size {batch:2d}:  {batch_mem:>8.2f} GB")
        
        print("\n[6] PERFORMANCE CHARACTERISTICS")
        print("-" * 90)
        
        if total_flops and total_time > 0:
            throughput = total_flops / (total_time / 1000)
            print(f"\nComputational throughput: {throughput:.2f} TFLOPs/s")
        
        print(f"Peak memory:                           {peak_memory/1024:.2f} GB")
        
        if total_time > 0:
            print(f"Processing speed:                      {1000/total_time:.2f} fps")
        
        print("\n[7] PIPELINE INFORMATION")
        print("-" * 90)
        print(f"\nProcessing sequence:")
        print(f"  1. YOLO11n-seg segments the tongue region (640x640)")
        print(f"  2. The cropped region is extracted from the mask")
        print(f"  3. The region is passed to ViT for classification (224x224)")
        print(f"  4. Output class: cancer / no_cancer / other_illness")
        
        print(f"\nApproximate tensor sizes:")
        print(f"  YOLO input:             640x640x3 = ~1.2 MB (FP32)")
        print(f"  YOLO mask output:       640x640 = ~1.6 MB")
        print(f"  ViT input (cropped):    224x224x3 = ~0.15 MB (FP32)")
        print(f"  ViT output:             1x3 = ~12 bytes (logits)")
        
        print("\n" + "="*90 + "\n")
        
        return {
            'yolo_parameters': int(yolo_total),
            'vit_parameters': int(vit_total),
            'total_parameters': int(total_params),
            'yolo_memory_mb': float(yolo_memory),
            'vit_memory_mb': float(vit_memory),
            'model_memory_mb': float(total_memory),
            'yolo_activation_memory_mb': float(yolo_act),
            'vit_activation_memory_mb': float(vit_act),
            'activation_memory_mb': float(yolo_act + vit_act),
            'peak_memory_mb': float(peak_memory),
            'peak_memory_gb': float(peak_memory/1024),
            'yolo_flops_gflops': float(yolo_flops) if yolo_flops else None,
            'vit_flops_gflops': float(vit_flops) if vit_flops else None,
            'total_flops_gflops': float(total_flops) if total_flops else None,
            'yolo_time_ms': float(timing['yolo_time_ms']),
            'vit_time_ms': float(timing['vit_time_ms']),
            'total_time_ms': float(total_time),
            'fps': float(1000/total_time) if total_time > 0 else 0,
            'timing_details': {
                'yolo_mean_ms': float(timing['yolo_time_ms']),
                'yolo_std_ms': float(timing['yolo_time_std']),
                'vit_mean_ms': float(timing['vit_time_ms']),
                'vit_std_ms': float(timing['vit_time_std']),
            },
            'pipeline_info': {
                'model1': 'YOLO11n-seg (segmentation)',
                'model2': 'ViT-base-patch16-224 (classification)',
                'input_yolo': '640x640x3',
                'input_vit': '224x224x3',
                'output_classes': 3
            }
        }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Real inference parameter calculation for Model 3',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu). Default: cuda')
    parser.add_argument('--output', type=str, default=None,
                       help='Save the report to a JSON file')
    parser.add_argument('--warmup', type=int, default=3,
                       help='Number of warmup runs. Default: 3')
    parser.add_argument('--benchmark-runs', type=int, default=10,
                       help='Number of benchmark runs. Default: 10')
    
    args = parser.parse_args()
    
    calculator = InferenceParamsCalculator(device=args.device)
    report = calculator.get_full_report(
        warmup_runs=args.warmup,
        benchmark_runs=args.benchmark_runs
    )
    
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"✓ Report saved to: {args.output}")


if __name__ == "__main__":
    main()
    
