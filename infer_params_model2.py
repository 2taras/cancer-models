import torch
import torch.nn as nn
from torchvision.models import resnet18
from ultralytics import YOLO
from fvcore.nn import FlopCountAnalysis
import numpy as np
import time
import json

class InferenceParamsCalculator:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.yolo_model = None
        self.cls_model = None
        print(f"Using device: {self.device}")
    
    def build_models(self):
        print("\nBuilding models...")
        
        try:
            self.yolo_model = YOLO('yolo11n-seg.pt')
            print("✓ YOLO11n-seg model loaded successfully")
        except Exception as e:
            print(f"✗ YOLO model loading error: {e}")
            self.yolo_model = None
        
        self.cls_model = resnet18(pretrained=True).to(self.device)
        self.cls_model.fc = nn.Linear(self.cls_model.fc.in_features, 3)
        self.cls_model = self.cls_model.to(self.device)
        print("✓ ResNet18 model loaded successfully")
        
        print("✓ Models built successfully")
    
    def count_parameters(self, model):
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total, trainable
    
    def count_yolo_parameters(self):
        if self.yolo_model is None:
            return 0, 0
        
        try:
            total = 0
            trainable = 0
            for param in self.yolo_model.model.parameters():
                total += param.numel()
                if param.requires_grad:
                    trainable += param.numel()
            return total, trainable
        except Exception as e:
            print(f"Warning: Could not count YOLO parameters: {e}")
            return 0, 0
    
    def calculate_memory_usage(self, total_params, dtype=torch.float32):
        bytes_per_param = torch.tensor(0, dtype=dtype).element_size()
        memory_mb = (total_params * bytes_per_param) / (1024 ** 2)
        return memory_mb
    
    def calculate_flops_real(self):
        print("\n[Профилирование] Расчет FLOPs...")
        
        yolo_flops_total = None
        if self.yolo_model is not None:
            yolo_input = torch.randn(1, 3, 640, 640, device=self.device)
            try:
                yolo_flops_analyzer = FlopCountAnalysis(self.yolo_model.model, yolo_input)
                yolo_flops_total = yolo_flops_analyzer.total() / 1e9
                print(f"  ✓ YOLO11n-seg: {yolo_flops_total:.2f} GFLOPs")
            except Exception as e:
                print(f"  ✗ YOLO FLOPs error: {e}")
        
        cls_input = torch.randn(1, 3, 224, 224, device=self.device)
        try:
            cls_flops_analyzer = FlopCountAnalysis(self.cls_model, cls_input)
            cls_flops_total = cls_flops_analyzer.total() / 1e9
            print(f"  ✓ Classification ResNet18: {cls_flops_total:.2f} GFLOPs")
        except Exception as e:
            print(f"  ✗ Classification FLOPs error: {e}")
            cls_flops_total = None
        
        return yolo_flops_total, cls_flops_total
    
    def profile_activation_memory_real(self):
        print("\n[Профилирование] Память активаций...")
        
        yolo_activation_mem = 0
        cls_activation_mem = 0
        
        if self.yolo_model is not None:
            yolo_input = torch.randn(1, 3, 640, 640, device=self.device)
            self.yolo_model.model.eval()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                mem_before = torch.cuda.memory_allocated()
            
            with torch.no_grad():
                try:
                    _ = self.yolo_model.model(yolo_input)
                except Exception as e:
                    print(f"  ⚠ YOLO inference error: {e}")
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                mem_after = torch.cuda.max_memory_allocated()
                yolo_activation_mem = (mem_after - mem_before) / (1024 ** 2)
            
            print(f"  ✓ YOLO activations: {yolo_activation_mem:.2f} MB")
        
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
        
        return yolo_activation_mem, cls_activation_mem
    
    def benchmark_inference_time_real(self, warmup_runs=3, benchmark_runs=10):
        print(f"\n[Профилирование] Время inference ({benchmark_runs} прогонов)...")
        
        yolo_time_mean = 0
        yolo_time_std = 0
        
        if self.yolo_model is not None:
            yolo_input = torch.randn(1, 3, 640, 640, device=self.device)
            self.yolo_model.model.eval()
            
            with torch.no_grad():
                for _ in range(warmup_runs):
                    try:
                        _ = self.yolo_model.model(yolo_input)
                    except Exception:
                        pass
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            yolo_times = []
            with torch.no_grad():
                for _ in range(benchmark_runs):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    
                    try:
                        _ = self.yolo_model.model(yolo_input)
                    except Exception:
                        pass
                    
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    end = time.perf_counter()
                    yolo_times.append((end - start) * 1000)
            
            yolo_time_mean = np.mean(yolo_times)
            yolo_time_std = np.std(yolo_times)
            print(f"  ✓ YOLO11n-seg: {yolo_time_mean:.2f} ± {yolo_time_std:.2f} ms")
        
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
        print(f"  ✓ Classification ResNet18: {cls_time_mean:.2f} ± {cls_time_std:.2f} ms")
        
        return {
            'yolo_time_ms': yolo_time_mean,
            'yolo_time_std': yolo_time_std,
            'cls_time_ms': cls_time_mean,
            'cls_time_std': cls_time_std,
        }
    
    def get_full_report(self, warmup_runs=3, benchmark_runs=10):
        self.build_models()
        
        print("\n" + "="*90)
        print("РЕАЛЬНЫЙ ОТЧЕТ ПАРАМЕТРОВ INFERENCE - MODEL 2".center(90))
        print("YOLO11n-seg + ResNet18".center(90))
        print("="*90)
        
        print("\n[1] ПАРАМЕТРЫ МОДЕЛЕЙ")
        print("-" * 90)
        
        yolo_total, yolo_trainable = self.count_yolo_parameters()
        cls_total, cls_trainable = self.count_parameters(self.cls_model)
        
        print(f"\nDetection/Segmentation Model (YOLO11n-seg):")
        print(f"  Всего параметров:        {yolo_total:>15,} ({yolo_total/1e6:>8.2f}M)")
        print(f"  Тренируемых параметров:  {yolo_trainable:>15,} ({yolo_trainable/1e6:>8.2f}M)")
        
        print(f"\nClassification Model (ResNet18):")
        print(f"  Всего параметров:        {cls_total:>15,} ({cls_total/1e6:>8.2f}M)")
        print(f"  Тренируемых параметров:  {cls_trainable:>15,} ({cls_trainable/1e6:>8.2f}M)")
        
        total_params = yolo_total + cls_total
        print(f"\nОбщие параметры (обе модели): {total_params:>12,} ({total_params/1e6:>8.2f}M)")
        
        print("\n[2] ПОТРЕБЛЕНИЕ ПАМЯТИ (FP32)")
        print("-" * 90)
        
        yolo_memory = self.calculate_memory_usage(yolo_total)
        cls_memory = self.calculate_memory_usage(cls_total)
        total_memory = yolo_memory + cls_memory
        
        print(f"\nВеса моделей:")
        print(f"  YOLO11n-seg model:       {yolo_memory:>15.2f} MB")
        print(f"  Classification model:    {cls_memory:>15.2f} MB")
        print(f"  Всего весов:             {total_memory:>15.2f} MB ({total_memory/1024:.2f} GB)")
        
        yolo_act, cls_act = self.profile_activation_memory_real()
        print(f"\nАктивации (forward pass, batch size=1):")
        print(f"  YOLO11n-seg model:       {yolo_act:>15.2f} MB")
        print(f"  Classification model:    {cls_act:>15.2f} MB")
        print(f"  Всего активаций:         {yolo_act + cls_act:>15.2f} MB")
        
        peak_memory = total_memory + yolo_act + cls_act
        print(f"\nПиковая память (веса + активации): {peak_memory:>12.2f} MB ({peak_memory/1024:.2f} GB)")
        
        print("\n[3] ВЫЧИСЛИТЕЛЬНАЯ СЛОЖНОСТЬ (FLOPs)")
        print("-" * 90)
        
        yolo_flops, cls_flops = self.calculate_flops_real()
        
        if yolo_flops is not None and cls_flops is not None:
            total_flops = yolo_flops + cls_flops
            print(f"\nYOLO11n-seg (640x640):   {yolo_flops:>15.2f} GFLOPs")
            print(f"Classification (224x224): {cls_flops:>15.2f} GFLOPs")
            print(f"Всего per inference:     {total_flops:>15.2f} GFLOPs")
        else:
            print("\n✗ Расчет FLOPs частично не удался")
            total_flops = None
        
        print("\n[4] БЕНЧМАРК ВРЕМЕНИ INFERENCE")
        print("-" * 90)
        
        timing = self.benchmark_inference_time_real(warmup_runs, benchmark_runs)
        total_time = timing['yolo_time_ms'] + timing['cls_time_ms']
        
        print(f"\nПо компонентам:")
        print(f"  YOLO11n-seg:            {timing['yolo_time_ms']:>8.2f} ± {timing['yolo_time_std']:>6.2f} ms")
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
            batch_mem = (total_memory + (yolo_act + cls_act) * batch) / 1024
            print(f"  Batch size {batch:2d}:  {batch_mem:>8.2f} GB")
        
        print("\n[6] ХАРАКТЕРИСТИКИ ПРОИЗВОДИТЕЛЬНОСТИ")
        print("-" * 90)
        
        if total_flops:
            throughput = total_flops / (total_time / 1000)
            print(f"\nВычислительная пропускная способность: {throughput:.2f} TFLOPs/s")
        
        print(f"Пиковая память:                        {peak_memory/1024:.2f} GB")
        print(f"Скорость обработки:                    {1000/total_time:.2f} fps")
        
        print("\n[7] СРАВНИТЕЛЬНЫЙ АНАЛИЗ")
        print("-" * 90)
        print(f"\nModel 2 vs Model 1:")
        print(f"  Model 2 - всего параметров:  {total_params/1e6:.2f}M")
        print(f"  Model 1 - всего параметров:  ~129.00M (DeepLabV3Plus + ResNet18)")
        print(f"  Разница:                     {'Меньше' if total_params < 129e6 else 'Больше'}")
        print(f"\n  Model 2 - пиковая память:    {peak_memory/1024:.2f} GB")
        print(f"  Model 1 - пиковая память:    ~3.50 GB")
        
        print("\n" + "="*90 + "\n")
        
        return {
            'yolo_parameters': int(yolo_total),
            'cls_parameters': int(cls_total),
            'total_parameters': int(total_params),
            'yolo_memory_mb': float(yolo_memory),
            'cls_memory_mb': float(cls_memory),
            'model_memory_mb': float(total_memory),
            'yolo_activation_memory_mb': float(yolo_act),
            'cls_activation_memory_mb': float(cls_act),
            'activation_memory_mb': float(yolo_act + cls_act),
            'peak_memory_mb': float(peak_memory),
            'peak_memory_gb': float(peak_memory/1024),
            'yolo_flops_gflops': float(yolo_flops) if yolo_flops else None,
            'cls_flops_gflops': float(cls_flops) if cls_flops else None,
            'total_flops_gflops': float(total_flops) if total_flops else None,
            'yolo_time_ms': float(timing['yolo_time_ms']),
            'classification_time_ms': float(timing['cls_time_ms']),
            'total_time_ms': float(total_time),
            'timing_details': {
                'yolo_mean_ms': float(timing['yolo_time_ms']),
                'yolo_std_ms': float(timing['yolo_time_std']),
                'cls_mean_ms': float(timing['cls_time_ms']),
                'cls_std_ms': float(timing['cls_time_std']),
            }
        }

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Реальный расчет параметров inference для Model 2',
        formatter_class=argparse.RawDescriptionHelpFormatter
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

if __name__ == "__main__":
    main()