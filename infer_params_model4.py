import torch
import torch.nn as nn
from transformers import ViTForImageClassification
import segmentation_models_pytorch as smp
from fvcore.nn import FlopCountAnalysis
import numpy as np
import time
import json

class InferenceParamsCalculator:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.seg_model = None
        self.cls_model = None
        print(f"Using device: {self.device}")
    
    def build_models(self):
        print("\nBuilding models...")
        
        self.seg_model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet",
            in_channels=3,
            classes=2
        ).to(self.device)
        
        self.cls_model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=3,
            ignore_mismatched_sizes=True
        ).to(self.device)
        
        print("✓ Models built successfully")
    
    def count_parameters(self, model):
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total, trainable
    
    def calculate_memory_usage(self, total_params, dtype=torch.float32):
        bytes_per_param = torch.tensor(0, dtype=dtype).element_size()
        memory_mb = (total_params * bytes_per_param) / (1024 ** 2)
        return memory_mb
    
    def calculate_flops_real(self):
        print("\n[Профилирование] Расчет FLOPs...")
        
        seg_input = torch.randn(1, 3, 512, 512, device=self.device)
        try:
            seg_flops_analyzer = FlopCountAnalysis(self.seg_model, seg_input)
            seg_flops_total = seg_flops_analyzer.total() / 1e9
            print(f"  ✓ Segmentation (DeepLabV3Plus+ResNet50): {seg_flops_total:.2f} GFLOPs")
        except Exception as e:
            print(f"  ✗ Segmentation FLOPs error: {e}")
            seg_flops_total = None
        
        cls_input = torch.randn(1, 3, 224, 224, device=self.device)
        try:
            cls_flops_analyzer = FlopCountAnalysis(self.cls_model, cls_input)
            cls_flops_total = cls_flops_analyzer.total() / 1e9
            print(f"  ✓ Classification (ViT): {cls_flops_total:.2f} GFLOPs")
        except Exception as e:
            print(f"  ✗ Classification FLOPs error: {e}")
            cls_flops_total = None
        
        return seg_flops_total, cls_flops_total
    
    def profile_activation_memory_real(self):
        print("\n[Профилирование] Память активаций...")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        seg_input = torch.randn(1, 3, 512, 512, device=self.device)
        self.seg_model.eval()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated()
        
        with torch.no_grad():
            _ = self.seg_model(seg_input)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after = torch.cuda.max_memory_allocated()
            seg_activation_mem = (mem_after - mem_before) / (1024 ** 2)
        else:
            seg_activation_mem = 0
        
        print(f"  ✓ Segmentation activations: {seg_activation_mem:.2f} MB")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        cls_input = torch.randn(1, 3, 224, 224, device=self.device)
        self.cls_model.eval()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated()
        
        with torch.no_grad():
            _ = self.cls_model(cls_input)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after = torch.cuda.max_memory_allocated()
            cls_activation_mem = (mem_after - mem_before) / (1024 ** 2)
        else:
            cls_activation_mem = 0
        
        print(f"  ✓ Classification activations: {cls_activation_mem:.2f} MB")
        
        return seg_activation_mem, cls_activation_mem
    
    def benchmark_inference_time_real(self, warmup_runs=3, benchmark_runs=10):
        print(f"\n[Профилирование] Время inference ({benchmark_runs} прогонов)...")
        
        seg_input = torch.randn(1, 3, 512, 512, device=self.device)
        self.seg_model.eval()
        
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = self.seg_model(seg_input)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        seg_times = []
        with torch.no_grad():
            for _ in range(benchmark_runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                
                _ = self.seg_model(seg_input)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                end = time.perf_counter()
                seg_times.append((end - start) * 1000)
        
        seg_time_mean = np.mean(seg_times)
        seg_time_std = np.std(seg_times)
        print(f"  ✓ Segmentation: {seg_time_mean:.2f} ± {seg_time_std:.2f} ms")
        
        cls_input = torch.randn(1, 3, 224, 224, device=self.device)
        self.cls_model.eval()
        
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = self.cls_model(cls_input)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        cls_times = []
        with torch.no_grad():
            for _ in range(benchmark_runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                
                _ = self.cls_model(cls_input)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                end = time.perf_counter()
                cls_times.append((end - start) * 1000)
        
        cls_time_mean = np.mean(cls_times)
        cls_time_std = np.std(cls_times)
        print(f"  ✓ Classification: {cls_time_mean:.2f} ± {cls_time_std:.2f} ms")
        
        return {
            'seg_time_ms': seg_time_mean,
            'seg_time_std': seg_time_std,
            'cls_time_ms': cls_time_mean,
            'cls_time_std': cls_time_std,
        }
    
    def get_full_report(self, warmup_runs=3, benchmark_runs=10):
        self.build_models()
        
        print("\n" + "="*90)
        print("РЕАЛЬНЫЙ ОТЧЕТ ПАРАМЕТРОВ INFERENCE - MODEL 4".center(90))
        print("DeepLabV3Plus + ResNet50 + Vision Transformer".center(90))
        print("="*90)
        
        print("\n[1] ПАРАМЕТРЫ МОДЕЛЕЙ")
        print("-" * 90)
        
        seg_total, seg_trainable = self.count_parameters(self.seg_model)
        cls_total, cls_trainable = self.count_parameters(self.cls_model)
        
        print(f"\nSegmentation Model (DeepLabV3Plus + ResNet50):")
        print(f"  Всего параметров:        {seg_total:>15,} ({seg_total/1e6:>8.2f}M)")
        print(f"  Тренируемых параметров:  {seg_trainable:>15,} ({seg_trainable/1e6:>8.2f}M)")
        
        print(f"\nClassification Model (Vision Transformer):")
        print(f"  Всего параметров:        {cls_total:>15,} ({cls_total/1e6:>8.2f}M)")
        print(f"  Тренируемых параметров:  {cls_trainable:>15,} ({cls_trainable/1e6:>8.2f}M)")
        
        total_params = seg_total + cls_total
        print(f"\nОбщие параметры (обе модели): {total_params:>12,} ({total_params/1e6:>8.2f}M)")
        
        print("\n[2] ПОТРЕБЛЕНИЕ ПАМЯТИ (FP32)")
        print("-" * 90)
        
        seg_memory = self.calculate_memory_usage(seg_total)
        cls_memory = self.calculate_memory_usage(cls_total)
        total_memory = seg_memory + cls_memory
        
        print(f"\nВеса моделей:")
        print(f"  Segmentation model:      {seg_memory:>15.2f} MB")
        print(f"  Classification model:    {cls_memory:>15.2f} MB")
        print(f"  Всего весов:             {total_memory:>15.2f} MB ({total_memory/1024:.2f} GB)")
        
        seg_act, cls_act = self.profile_activation_memory_real()
        print(f"\nАктивации (forward pass, batch size=1):")
        print(f"  Segmentation model:      {seg_act:>15.2f} MB")
        print(f"  Classification model:    {cls_act:>15.2f} MB")
        print(f"  Всего активаций:         {seg_act + cls_act:>15.2f} MB")
        
        peak_memory = total_memory + seg_act + cls_act
        print(f"\nПиковая память (веса + активации): {peak_memory:>12.2f} MB ({peak_memory/1024:.2f} GB)")
        
        print("\n[3] ВЫЧИСЛИТЕЛЬНАЯ СЛОЖНОСТЬ (FLOPs)")
        print("-" * 90)
        
        seg_flops, cls_flops = self.calculate_flops_real()
        
        if seg_flops and cls_flops:
            total_flops = seg_flops + cls_flops
            print(f"\nSegmentation (512x512):  {seg_flops:>15.2f} GFLOPs")
            print(f"Classification (224x224): {cls_flops:>15.2f} GFLOPs")
            print(f"Всего per inference:     {total_flops:>15.2f} GFLOPs")
        else:
            print("\n✗ Расчет FLOPs частично не удался")
            total_flops = None
        
        print("\n[4] БЕНЧМАРК ВРЕМЕНИ INFERENCE")
        print("-" * 90)
        
        timing = self.benchmark_inference_time_real(warmup_runs, benchmark_runs)
        total_time = timing['seg_time_ms'] + timing['cls_time_ms']
        
        print(f"\nПо компонентам:")
        print(f"  Segmentation:           {timing['seg_time_ms']:>8.2f} ± {timing['seg_time_std']:>6.2f} ms")
        print(f"  Classification:         {timing['cls_time_ms']:>8.2f} ± {timing['cls_time_std']:>6.2f} ms")
        print(f"  {'─'*50}")
        print(f"  ВСЕГО (batch size=1):   {total_time:>8.2f}           ms")
        
        print("\n[5] ТРЕБОВАНИЯ К ОБОРУДОВАНИЮ")
        print("-" * 90)
        
        print(f"\nГПУ память:")
        print(f"  Минимум (с оптимизацией):   {peak_memory * 1.5 / 1024:>8.2f} GB")
        print(f"  Рекомендуется (с запасом):  {peak_memory * 2.5 / 1024:>8.2f} GB")
        
        print(f"\nПамять VRAM для разных batch sizes:")
        for batch in [1, 4, 8, 16, 32]:
            batch_mem = (total_memory + (seg_act + cls_act) * batch) / 1024
            print(f"  Batch size {batch:2d}:  {batch_mem:>8.2f} GB")
        
        print("\n[6] ХАРАКТЕРИСТИКИ ПРОИЗВОДИТЕЛЬНОСТИ")
        print("-" * 90)
        
        if total_flops:
            throughput = total_flops / (total_time / 1000)
            print(f"\nВычислительная пропускная способность: {throughput:.2f} TFLOPs/s")
        
        print(f"Пиковая память:                        {peak_memory/1024:.2f} GB")
        print(f"Скорость обработки:                    {1000/total_time:.2f} fps")
        
        print("\n[7] РЕКОМЕНДАЦИИ ПО CPU И СИСТЕМНОЙ ПАМЯТИ")
        print("-" * 90)
        
        print(f"\nДля CPU inference (без GPU):")
        cpu_time_estimate = total_time * 50
        print(f"  Предполагаемое время inference: {cpu_time_estimate:.0f} ms ({cpu_time_estimate/1000:.1f} сек)")
        print(f"  Рекомендуемый CPU: Intel i7/i9 или AMD Ryzen 7/9")
        print(f"  Минимум ядер: 8 (рекомендуется 12-16)")
        
        print(f"\nДля системной памяти (RAM):")
        system_memory_min = peak_memory / 1024 * 1.5 + 4
        system_memory_rec = peak_memory / 1024 * 2.5 + 8
        print(f"  Минимум: {system_memory_min:.1f} GB")
        print(f"  Рекомендуется: {system_memory_rec:.1f} GB")
        
        print(f"\nДля хранения моделей:")
        print(f"  Требуемое место на диске: {total_memory/1024:.2f} GB")
        
        print("\n" + "="*90 + "\n")
        
        return {
            'model_name': 'Model 4 (DeepLabV3Plus + ViT)',
            'seg_model_name': 'DeepLabV3Plus (ResNet50)',
            'cls_model_name': 'Vision Transformer (ViT-Base)',
            'seg_parameters': int(seg_total),
            'cls_parameters': int(cls_total),
            'total_parameters': int(total_params),
            'seg_memory_mb': float(seg_memory),
            'cls_memory_mb': float(cls_memory),
            'model_memory_mb': float(total_memory),
            'model_memory_gb': float(total_memory/1024),
            'seg_activation_memory_mb': float(seg_act),
            'cls_activation_memory_mb': float(cls_act),
            'activation_memory_mb': float(seg_act + cls_act),
            'peak_memory_mb': float(peak_memory),
            'peak_memory_gb': float(peak_memory/1024),
            'seg_flops_gflops': float(seg_flops) if seg_flops else None,
            'cls_flops_gflops': float(cls_flops) if cls_flops else None,
            'total_flops_gflops': float(total_flops) if total_flops else None,
            'segmentation_time_ms': float(timing['seg_time_ms']),
            'classification_time_ms': float(timing['cls_time_ms']),
            'total_time_ms': float(total_time),
            'fps': float(1000 / total_time),
            'timing_details': {
                'seg_mean_ms': float(timing['seg_time_ms']),
                'seg_std_ms': float(timing['seg_time_std']),
                'cls_mean_ms': float(timing['cls_time_ms']),
                'cls_std_ms': float(timing['cls_time_std']),
            },
            'hardware_requirements': {
                'min_vram_gb': float(peak_memory * 1.5 / 1024),
                'recommended_vram_gb': float(peak_memory * 2.5 / 1024),
                'min_ram_gb': float(peak_memory / 1024 * 1.5 + 4),
                'recommended_ram_gb': float(peak_memory / 1024 * 2.5 + 8),
                'disk_space_gb': float(total_memory / 1024),
                'estimated_cpu_inference_time_ms': float(total_time * 50),
                'recommended_cpu': 'Intel i7/i9 or AMD Ryzen 7/9',
                'min_cpu_cores': 8,
                'recommended_cpu_cores': 16,
            },
            'batch_size_memory_gb': {
                str(bs): float((total_memory + (seg_act + cls_act) * bs) / 1024)
                for bs in [1, 4, 8, 16, 32]
            }
        }

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Реальный расчет параметров inference для Model 4',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python infer_params_model4.py
  python infer_params_model4.py --device cuda
  python infer_params_model4.py --device cpu --output model4_params.json
  python infer_params_model4.py --warmup 5 --benchmark-runs 20
        """
    )
    parser.add_argument('--device', type=str, default='cuda',
                       help='Устройство (cuda/cpu). Default: cuda')
    parser.add_argument('--output', type=str, default=None,
                       help='Сохранить отчет в JSON файл')
    parser.add_argument('--warmup', type=int, default=3,
                       help='Количество warmup прогонов. Default: 3')
    parser.add_argument('--benchmark-runs', type=int, default=10,
                       help='Количество бенчмарк прогонов. Default: 10')
    
    args = parser.parse_args()
    
    calculator = InferenceParamsCalculator(device=args.device)
    report = calculator.get_full_report(
        warmup_runs=args.warmup,
        benchmark_runs=args.benchmark_runs
    )
    
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"✓ Отчет сохранен в: {args.output}")
    
    default_output = 'model4_inference_params.json'
    with open(default_output, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"✓ Отчет также сохранен в: {default_output}")

if __name__ == "__main__":
    main()