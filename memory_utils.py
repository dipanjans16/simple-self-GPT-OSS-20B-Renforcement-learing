#!/usr/bin/env python3
"""
Memory monitoring and optimization utilities for GPT-OSS-20B RL training
"""

import torch
import psutil
import GPUtil
import gc
import logging
import time
import threading
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from contextlib import contextmanager

logger = logging.getLogger(__name__)

@dataclass
class MemorySnapshot:
    """Snapshot of memory usage at a point in time"""
    timestamp: float
    gpu_memory_allocated: Dict[int, float]  # GB per GPU
    gpu_memory_reserved: Dict[int, float]   # GB per GPU
    gpu_memory_free: Dict[int, float]       # GB per GPU
    system_memory_used: float              # GB
    system_memory_available: float         # GB
    process_memory_used: float             # GB

class MemoryMonitor:
    """Continuous memory monitoring and optimization"""

    def __init__(self, monitoring_interval: float = 5.0):
        self.monitoring_interval = monitoring_interval
        self.snapshots: List[MemorySnapshot] = []
        self.monitoring_thread: Optional[threading.Thread] = None
        self.is_monitoring = False
        self.max_snapshots = 1000  # Keep last 1000 snapshots

    def start_monitoring(self):
        """Start continuous memory monitoring"""
        if self.is_monitoring:
            logger.warning("Memory monitoring already running")
            return

        self.is_monitoring = True
        self.monitoring_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitoring_thread.start()
        logger.info("Memory monitoring started")

    def stop_monitoring(self):
        """Stop continuous memory monitoring"""
        self.is_monitoring = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=10)
        logger.info("Memory monitoring stopped")

    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.is_monitoring:
            try:
                snapshot = self.take_snapshot()
                self.snapshots.append(snapshot)

                # Keep only recent snapshots
                if len(self.snapshots) > self.max_snapshots:
                    self.snapshots = self.snapshots[-self.max_snapshots:]

                time.sleep(self.monitoring_interval)
            except Exception as e:
                logger.error(f"Error in memory monitoring: {e}")
                time.sleep(self.monitoring_interval)

    def take_snapshot(self) -> MemorySnapshot:
        """Take a snapshot of current memory usage"""
        timestamp = time.time()

        # GPU memory
        gpu_allocated = {}
        gpu_reserved = {}
        gpu_free = {}

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / (1024**3)  # Convert to GB
                reserved = torch.cuda.memory_reserved(i) / (1024**3)

                # Get GPU info
                try:
                    gpu = GPUtil.getGPUs()[i]
                    total_memory = gpu.memoryTotal / 1024  # Convert MB to GB
                    used_memory = gpu.memoryUsed / 1024
                    free_memory = total_memory - used_memory
                except (IndexError, AttributeError):
                    free_memory = 0

                gpu_allocated[i] = allocated
                gpu_reserved[i] = reserved
                gpu_free[i] = free_memory

        # System memory
        system_memory = psutil.virtual_memory()
        system_used = system_memory.used / (1024**3)
        system_available = system_memory.available / (1024**3)

        # Process memory
        process = psutil.Process()
        process_memory = process.memory_info().rss / (1024**3)

        return MemorySnapshot(
            timestamp=timestamp,
            gpu_memory_allocated=gpu_allocated,
            gpu_memory_reserved=gpu_reserved,
            gpu_memory_free=gpu_free,
            system_memory_used=system_used,
            system_memory_available=system_available,
            process_memory_used=process_memory
        )

    def get_memory_summary(self) -> Dict[str, Any]:
        """Get current memory summary"""
        snapshot = self.take_snapshot()

        summary = {
            "timestamp": snapshot.timestamp,
            "gpu_count": len(snapshot.gpu_memory_allocated),
            "total_gpu_allocated": sum(snapshot.gpu_memory_allocated.values()),
            "total_gpu_reserved": sum(snapshot.gpu_memory_reserved.values()),
            "total_gpu_free": sum(snapshot.gpu_memory_free.values()),
            "system_memory_used_gb": snapshot.system_memory_used,
            "system_memory_available_gb": snapshot.system_memory_available,
            "process_memory_used_gb": snapshot.process_memory_used,
            "gpu_details": []
        }

        # Add per-GPU details
        for gpu_id in snapshot.gpu_memory_allocated:
            gpu_detail = {
                "gpu_id": gpu_id,
                "allocated_gb": snapshot.gpu_memory_allocated[gpu_id],
                "reserved_gb": snapshot.gpu_memory_reserved[gpu_id],
                "free_gb": snapshot.gpu_memory_free[gpu_id]
            }

            # Add GPU name if available
            try:
                gpu_detail["name"] = torch.cuda.get_device_name(gpu_id)
            except:
                gpu_detail["name"] = f"GPU {gpu_id}"

            summary["gpu_details"].append(gpu_detail)

        return summary

    def log_memory_status(self):
        """Log current memory status"""
        summary = self.get_memory_summary()

        logger.info("=== Memory Status ===")
        logger.info(f"System Memory: {summary['system_memory_used_gb']:.2f}GB used, "
                   f"{summary['system_memory_available_gb']:.2f}GB available")
        logger.info(f"Process Memory: {summary['process_memory_used_gb']:.2f}GB")

        if summary["gpu_count"] > 0:
            logger.info(f"Total GPU Memory: {summary['total_gpu_allocated']:.2f}GB allocated, "
                       f"{summary['total_gpu_reserved']:.2f}GB reserved")

            for gpu_detail in summary["gpu_details"]:
                logger.info(f"  {gpu_detail['name']}: "
                           f"{gpu_detail['allocated_gb']:.2f}GB allocated, "
                           f"{gpu_detail['reserved_gb']:.2f}GB reserved, "
                           f"{gpu_detail['free_gb']:.2f}GB free")

    def check_memory_pressure(self) -> Dict[str, bool]:
        """Check if we're under memory pressure"""
        summary = self.get_memory_summary()

        pressure = {
            "system_pressure": summary["system_memory_available_gb"] < 4.0,  # Less than 4GB available
            "gpu_pressure": False,
            "critical_pressure": False
        }

        # Check GPU pressure
        for gpu_detail in summary["gpu_details"]:
            if gpu_detail["free_gb"] < 2.0:  # Less than 2GB free
                pressure["gpu_pressure"] = True
            if gpu_detail["free_gb"] < 0.5:  # Less than 500MB free
                pressure["critical_pressure"] = True

        return pressure

    def get_optimization_suggestions(self) -> List[str]:
        """Get memory optimization suggestions based on current usage"""
        pressure = self.check_memory_pressure()
        suggestions = []

        if pressure["critical_pressure"]:
            suggestions.extend([
                "CRITICAL: Reduce batch size immediately",
                "CRITICAL: Enable gradient checkpointing",
                "CRITICAL: Use 4-bit quantization",
                "CRITICAL: Clear cache with torch.cuda.empty_cache()"
            ])

        elif pressure["gpu_pressure"]:
            suggestions.extend([
                "Consider reducing batch size",
                "Enable gradient checkpointing if not already enabled",
                "Use mixed precision training (fp16/bf16)",
                "Consider 8-bit optimizers"
            ])

        if pressure["system_pressure"]:
            suggestions.extend([
                "Reduce dataset worker processes",
                "Disable pin_memory in DataLoader",
                "Consider smaller sequence lengths"
            ])

        return suggestions

class MemoryOptimizer:
    """Automatic memory optimization utilities"""

    @staticmethod
    def clear_cache():
        """Clear all possible caches"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    @staticmethod
    def optimize_for_memory():
        """Apply general memory optimizations"""
        # Set memory allocation settings
        if torch.cuda.is_available():
            # Use memory-efficient attention if available
            try:
                torch.backends.cuda.enable_flash_sdp(True)
            except:
                pass

            # Set memory fraction
            torch.cuda.set_per_process_memory_fraction(0.95)

        # Garbage collection settings
        gc.set_threshold(700, 10, 10)

    @staticmethod
    def get_optimal_batch_size(model, tokenizer, max_length: int = 512,
                             target_memory_gb: float = 20.0) -> int:
        """
        Estimate optimal batch size for given memory target

        Args:
            model: The model
            tokenizer: The tokenizer
            max_length: Maximum sequence length
            target_memory_gb: Target memory usage in GB

        Returns:
            Suggested batch size
        """
        if not torch.cuda.is_available():
            return 1

        # Start with batch size 1 and measure memory
        batch_size = 1
        device = next(model.parameters()).device

        # Create dummy input
        dummy_input = tokenizer(
            "This is a test sentence for memory estimation.",
            return_tensors="pt",
            max_length=max_length,
            padding="max_length",
            truncation=True
        ).to(device)

        # Expand to batch
        dummy_input = {k: v.repeat(batch_size, 1) for k, v in dummy_input.items()}

        # Clear cache before measurement
        MemoryOptimizer.clear_cache()
        torch.cuda.reset_peak_memory_stats()

        try:
            with torch.no_grad():
                outputs = model(**dummy_input)
                loss = outputs.logits.sum()  # Dummy loss
                loss.backward()

            # Measure memory
            peak_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)

            # Estimate batch size that would use target memory
            estimated_batch_size = int(target_memory_gb / peak_memory_gb)

            # Conservative estimate (80% of calculated)
            optimal_batch_size = max(1, int(estimated_batch_size * 0.8))

            logger.info(f"Memory estimation: {peak_memory_gb:.2f}GB for batch size 1")
            logger.info(f"Suggested batch size for {target_memory_gb}GB target: {optimal_batch_size}")

            return optimal_batch_size

        except Exception as e:
            logger.error(f"Failed to estimate optimal batch size: {e}")
            return 1
        finally:
            MemoryOptimizer.clear_cache()

@contextmanager
def memory_profiler(name: str = "operation"):
    """Context manager for profiling memory usage of operations"""
    monitor = MemoryMonitor()

    logger.info(f"Starting memory profiling for: {name}")
    before = monitor.take_snapshot()

    try:
        yield monitor
    finally:
        after = monitor.take_snapshot()

        # Calculate differences
        gpu_diff = sum(after.gpu_memory_allocated.values()) - sum(before.gpu_memory_allocated.values())
        system_diff = after.system_memory_used - before.system_memory_used

        logger.info(f"Memory profiling results for '{name}':")
        logger.info(f"  GPU memory change: {gpu_diff:+.2f}GB")
        logger.info(f"  System memory change: {system_diff:+.2f}GB")

def setup_memory_optimization():
    """Setup recommended memory optimizations"""
    logger.info("Setting up memory optimizations...")

    # Apply general optimizations
    MemoryOptimizer.optimize_for_memory()

    # Clear initial cache
    MemoryOptimizer.clear_cache()

    logger.info("Memory optimizations applied")

def log_gpu_info():
    """Log detailed GPU information"""
    if not torch.cuda.is_available():
        logger.info("CUDA not available")
        return

    logger.info("=== GPU Information ===")
    for i in range(torch.cuda.device_count()):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)

        logger.info(f"GPU {i}: {gpu_name}")
        logger.info(f"  Total Memory: {gpu_memory:.2f}GB")
        logger.info(f"  Current Allocated: {torch.cuda.memory_allocated(i)/(1024**3):.2f}GB")
        logger.info(f"  Current Reserved: {torch.cuda.memory_reserved(i)/(1024**3):.2f}GB")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test memory monitoring
    monitor = MemoryMonitor(monitoring_interval=1.0)

    # Log initial state
    log_gpu_info()
    monitor.log_memory_status()

    # Test memory profiler
    with memory_profiler("test_operation"):
        # Simulate some memory usage
        if torch.cuda.is_available():
            x = torch.randn(1000, 1000).cuda()
            y = torch.matmul(x, x)
            del x, y

    print("Memory utilities test completed!")