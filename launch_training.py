#!/usr/bin/env python3
"""
Launch script for GPT-OSS-20B RL training with different configurations
"""

import argparse
import logging
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any

import torch
import wandb
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType

# Import our modules
from train_gpt_oss_20b_rl import GPTCodeRLTrainer, RLTrainingConfig
from docker_setup import SafeCodeExecutor, setup_docker_environment
from reward_scorer import AdvancedRewardScorer, ScoringCriteria, create_reward_function
from dataset_preparation import prepare_datasets_for_training
from memory_utils import MemoryMonitor, setup_memory_optimization, log_gpu_info

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class TrainingConfigManager:
    """Manage different training configurations based on hardware"""

    @staticmethod
    def get_rtx_4090_config() -> RLTrainingConfig:
        """Configuration optimized for RTX 4090 (24GB)"""
        return RLTrainingConfig(
            model_name="microsoft/gpt-oss-20b",
            max_length=512,
            batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=1e-5,
            num_epochs=3,
            warmup_steps=100,
            save_steps=500,
            logging_steps=10,
            load_in_4bit=True,
            use_gradient_checkpointing=True,
            use_8bit_optimizer=True,
            lora_r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            output_dir="./gpt-oss-20b-rl-rtx4090"
        )

    @staticmethod
    def get_a100_80gb_config() -> RLTrainingConfig:
        """Configuration optimized for A100 80GB"""
        return RLTrainingConfig(
            model_name="microsoft/gpt-oss-20b",
            max_length=1024,
            batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=1e-5,
            num_epochs=3,
            warmup_steps=100,
            save_steps=250,
            logging_steps=10,
            load_in_4bit=False,  # Enough memory for full precision
            use_gradient_checkpointing=False,
            use_8bit_optimizer=False,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            output_dir="./gpt-oss-20b-rl-a100"
        )

    @staticmethod
    def get_multi_gpu_config() -> RLTrainingConfig:
        """Configuration for multi-GPU setup (2x RTX 4090)"""
        return RLTrainingConfig(
            model_name="microsoft/gpt-oss-20b",
            max_length=768,
            batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=1e-5,
            num_epochs=3,
            warmup_steps=100,
            save_steps=250,
            logging_steps=10,
            load_in_4bit=True,
            use_gradient_checkpointing=True,
            use_8bit_optimizer=True,
            lora_r=12,
            lora_alpha=24,
            lora_dropout=0.1,
            output_dir="./gpt-oss-20b-rl-multi-gpu"
        )

    @staticmethod
    def get_budget_config() -> RLTrainingConfig:
        """Configuration for budget GPUs (14GB VRAM minimum)"""
        return RLTrainingConfig(
            model_name="microsoft/gpt-oss-20b",
            max_length=384,
            batch_size=1,
            gradient_accumulation_steps=32,  # Higher accumulation for effective larger batch
            learning_rate=5e-6,  # Lower learning rate for stability
            num_epochs=3,
            warmup_steps=150,
            save_steps=750,
            logging_steps=10,
            load_in_4bit=True,
            use_gradient_checkpointing=True,
            use_8bit_optimizer=True,
            lora_r=4,  # Smaller LoRA rank
            lora_alpha=8,
            lora_dropout=0.1,
            output_dir="./gpt-oss-20b-rl-budget"
        )

    @staticmethod
    def auto_detect_config() -> RLTrainingConfig:
        """Auto-detect optimal configuration based on available hardware"""
        if not torch.cuda.is_available():
            logger.error("CUDA not available. This training requires GPU.")
            sys.exit(1)

        gpu_count = torch.cuda.device_count()
        total_memory = 0

        for i in range(gpu_count):
            memory_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            total_memory += memory_gb
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)} - {memory_gb:.1f}GB")

        logger.info(f"Total GPU memory: {total_memory:.1f}GB across {gpu_count} GPU(s)")

        # Choose configuration based on total memory
        if total_memory >= 80:
            logger.info("Using A100 80GB configuration")
            return TrainingConfigManager.get_a100_80gb_config()
        elif total_memory >= 48 and gpu_count >= 2:
            logger.info("Using multi-GPU configuration")
            return TrainingConfigManager.get_multi_gpu_config()
        elif total_memory >= 24:
            logger.info("Using RTX 4090 configuration")
            return TrainingConfigManager.get_rtx_4090_config()
        elif total_memory >= 14:
            logger.info("Using budget configuration")
            return TrainingConfigManager.get_budget_config()
        else:
            logger.error(f"Insufficient GPU memory: {total_memory:.1f}GB. Minimum 14GB required.")
            sys.exit(1)

def setup_experiment_tracking(config: RLTrainingConfig, args):
    """Setup experiment tracking with wandb"""
    if args.no_wandb:
        logger.info("Skipping wandb initialization")
        return

    # Initialize wandb
    wandb.init(
        project="gpt-oss-20b-rl",
        name=f"rl-training-{config.output_dir.split('/')[-1]}",
        config={
            **config.__dict__,
            "script_args": vars(args)
        },
        tags=["gpt-oss-20b", "reinforcement-learning", "code-generation"]
    )

    logger.info("Experiment tracking initialized with wandb")

def validate_environment():
    """Validate that all required components are available"""
    logger.info("Validating environment...")

    # Check Docker
    try:
        executor = setup_docker_environment()
        if executor is None:
            logger.error("Failed to setup Docker environment")
            return False
        logger.info("✓ Docker environment validated")
    except Exception as e:
        logger.error(f"✗ Docker validation failed: {e}")
        return False

    # Check CUDA
    if not torch.cuda.is_available():
        logger.error("✗ CUDA not available")
        return False
    logger.info("✓ CUDA available")

    # Check GPU memory
    total_memory = sum(
        torch.cuda.get_device_properties(i).total_memory / (1024**3)
        for i in range(torch.cuda.device_count())
    )
    if total_memory < 14:
        logger.error(f"✗ Insufficient GPU memory: {total_memory:.1f}GB (minimum 14GB)")
        return False
    logger.info(f"✓ GPU memory sufficient: {total_memory:.1f}GB")

    return True

def main():
    parser = argparse.ArgumentParser(description="Launch GPT-OSS-20B RL Training")

    # Configuration options
    parser.add_argument(
        "--config",
        choices=["auto", "rtx4090", "a100", "multi-gpu", "budget"],
        default="auto",
        help="Training configuration preset"
    )

    # Dataset options
    parser.add_argument("--num-train-tasks", type=int, default=2000,
                       help="Number of training tasks")
    parser.add_argument("--num-eval-tasks", type=int, default=200,
                       help="Number of evaluation tasks")
    parser.add_argument("--dataset-dir", default="./datasets",
                       help="Directory for datasets")

    # Training options
    parser.add_argument("--resume-from", type=str, default=None,
                       help="Resume training from checkpoint")
    parser.add_argument("--dry-run", action="store_true",
                       help="Run setup without training")
    parser.add_argument("--validate-only", action="store_true",
                       help="Only validate environment")

    # Monitoring options
    parser.add_argument("--no-wandb", action="store_true",
                       help="Disable wandb logging")
    parser.add_argument("--monitor-memory", action="store_true",
                       help="Enable continuous memory monitoring")

    # Hardware-specific overrides
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Override batch size")
    parser.add_argument("--max-length", type=int, default=None,
                       help="Override max sequence length")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None,
                       help="Override gradient accumulation steps")

    args = parser.parse_args()

    # Validate environment first
    if not validate_environment():
        logger.error("Environment validation failed")
        sys.exit(1)

    if args.validate_only:
        logger.info("Environment validation successful!")
        return

    # Setup memory optimization
    setup_memory_optimization()
    log_gpu_info()

    # Get configuration
    config_map = {
        "auto": TrainingConfigManager.auto_detect_config,
        "rtx4090": TrainingConfigManager.get_rtx_4090_config,
        "a100": TrainingConfigManager.get_a100_80gb_config,
        "multi-gpu": TrainingConfigManager.get_multi_gpu_config,
        "budget": TrainingConfigManager.get_budget_config
    }

    config = config_map[args.config]()

    # Apply command-line overrides
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.max_length is not None:
        config.max_length = args.max_length
    if args.gradient_accumulation_steps is not None:
        config.gradient_accumulation_steps = args.gradient_accumulation_steps

    logger.info(f"Using configuration: {args.config}")
    logger.info(f"Output directory: {config.output_dir}")

    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)

    # Save configuration
    config_file = Path(config.output_dir) / "training_config.json"
    with open(config_file, 'w') as f:
        json.dump(config.__dict__, f, indent=2)

    # Setup experiment tracking
    setup_experiment_tracking(config, args)

    if args.dry_run:
        logger.info("Dry run completed. Configuration saved.")
        return

    # Prepare datasets
    logger.info("Preparing datasets...")
    train_dataset, eval_dataset = prepare_datasets_for_training(
        output_dir=args.dataset_dir,
        num_train_tasks=args.num_train_tasks,
        num_eval_tasks=args.num_eval_tasks
    )

    # Start memory monitoring if requested
    monitor = None
    if args.monitor_memory:
        monitor = MemoryMonitor(monitoring_interval=10.0)
        monitor.start_monitoring()

    try:
        # Create trainer
        logger.info("Initializing trainer...")
        trainer = GPTCodeRLTrainer(config)

        # Log initial memory status
        if monitor:
            monitor.log_memory_status()

        # Start training
        logger.info("Starting RL training...")
        trainer.train()

        logger.info("Training completed successfully!")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    finally:
        if monitor:
            monitor.stop_monitoring()
            logger.info("Final memory status:")
            monitor.log_memory_status()

        if not args.no_wandb:
            wandb.finish()

if __name__ == "__main__":
    main()