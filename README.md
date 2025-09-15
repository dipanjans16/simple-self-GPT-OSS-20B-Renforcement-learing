# GPT-OSS-20B Reinforcement Learning Training

This repository contains a complete implementation for training GPT-OSS-20B using reinforcement learning (RL) with Group Relative Policy Optimization (GRPO) for code generation tasks.

## Overview

The system implements:
- **GRPO Training**: Memory-efficient RL training that reduces requirements by ~50% compared to PPO
- **LLM-based Reward Scoring**: Uses the same model to evaluate generated code quality
- **Sandboxed Code Execution**: Safe execution environment using Docker containers
- **Multiple Hardware Configurations**: Optimized for RTX 4090, A100, and budget GPUs
- **Comprehensive Dataset**: Automated generation of coding tasks with varying difficulty levels

## Key Features

### 🚀 Efficient Training
- **GRPO Algorithm**: 50% less memory usage than traditional PPO
- **QLoRA Support**: Train on 14GB VRAM minimum
- **Memory Optimization**: Automatic memory monitoring and optimization
- **Multiple GPU Support**: Distributed training across multiple GPUs

### 🔒 Safe Code Execution
- **Docker Sandboxing**: Isolated execution environment
- **Resource Limits**: CPU and memory constraints
- **Security Hardening**: Network disabled, read-only filesystem
- **Timeout Protection**: Prevents infinite loops

### 🎯 Advanced Reward System
- **Multi-dimensional Scoring**: Correctness, execution success, code quality, output quality
- **LLM-based Evaluation**: Same model evaluates its own outputs
- **Static Code Analysis**: Additional quality metrics
- **Detailed Feedback**: Actionable improvement suggestions

## Hardware Requirements

Based on the GPU requirements analysis:

### Minimum (Budget Setup)
- **GPU**: 14GB VRAM (e.g., RTX 3080, RTX 4070 Ti)
- **RAM**: 32GB system RAM
- **Storage**: 200GB+ NVMe SSD

### Recommended (RTX 4090)
- **GPU**: RTX 4090 24GB
- **RAM**: 64GB system RAM
- **Storage**: 500GB+ NVMe SSD

### Professional (A100)
- **GPU**: A100 80GB
- **RAM**: 128GB+ system RAM
- **Storage**: 1TB+ NVMe SSD

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd gpt-rl

# Install dependencies
pip install -r requirements.txt

# Setup Docker (ensure Docker is installed and running)
python docker_setup.py
```

### 2. Validate Environment

```bash
python launch_training.py --validate-only
```

### 3. Start Training

**Auto-detect configuration (recommended):**
```bash
python launch_training.py --config auto
```

**Specific configurations:**
```bash
# RTX 4090 (24GB)
python launch_training.py --config rtx4090

# A100 80GB
python launch_training.py --config a100

# Budget setup (14GB minimum)
python launch_training.py --config budget

# Multi-GPU (2x RTX 4090)
python launch_training.py --config multi-gpu
```

### 4. Monitor Training

The system automatically logs to:
- **Console**: Real-time training progress
- **Weights & Biases**: Experiment tracking (use `--no-wandb` to disable)
- **Local files**: Model checkpoints and logs

## Configuration Options

### Training Parameters

```bash
# Custom batch size and sequence length
python launch_training.py --batch-size 2 --max-length 768

# Dataset size
python launch_training.py --num-train-tasks 5000 --num-eval-tasks 500

# Enable memory monitoring
python launch_training.py --monitor-memory

# Resume from checkpoint
python launch_training.py --resume-from ./checkpoints/checkpoint-1000
```

### Memory Optimization

The system automatically applies memory optimizations:
- 4-bit quantization (`load_in_4bit=True`)
- Gradient checkpointing
- 8-bit optimizers
- Mixed precision training
- Gradient accumulation

## File Structure

```
gpt-rl/
├── train_gpt_oss_20b_rl.py      # Main RL training implementation
├── launch_training.py            # Training launcher with configs
├── docker_setup.py              # Safe code execution environment
├── reward_scorer.py             # LLM-based reward system
├── dataset_preparation.py       # Dataset creation and management
├── memory_utils.py              # Memory monitoring and optimization
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── RF for GPT-OSS-20B.md       # Hardware requirements analysis
```

## Training Process

1. **Dataset Preparation**: Creates diverse coding tasks across multiple categories
2. **Model Loading**: Loads GPT-OSS-20B with memory optimizations
3. **LoRA Setup**: Configures parameter-efficient fine-tuning
4. **GRPO Training**: Runs reinforcement learning with code execution feedback
5. **Reward Scoring**: Evaluates generated code using LLM scoring + execution results
6. **Model Saving**: Saves trained model and adapters

## Monitoring and Debugging

### Memory Monitoring
```python
from memory_utils import MemoryMonitor

monitor = MemoryMonitor()
monitor.start_monitoring()
monitor.log_memory_status()
```

### Code Execution Testing
```python
from docker_setup import SafeCodeExecutor

executor = SafeCodeExecutor()
result = executor.execute_code("""
def factorial(n):
    return 1 if n <= 1 else n * factorial(n-1)
print(factorial(5))
""")
print(result)
```

### Reward System Testing
```python
from reward_scorer import AdvancedRewardScorer

# Test scoring system
scorer = AdvancedRewardScorer(model, tokenizer)
feedback = scorer.score_with_detailed_feedback(task, code, execution_result)
```

## Performance Expectations

### Training Time Estimates

| GPU Setup | Dataset Size | Training Time | Effective Batch Size |
|-----------|-------------|---------------|---------------------|
| RTX 4090 | 10K tasks | 48-72 hours | 16 |
| A100 80GB | 10K tasks | 24-36 hours | 16-32 |
| 2x RTX 4090 | 10K tasks | 24-48 hours | 32 |
| Budget GPU | 10K tasks | 72-96 hours | 16-32 |

### Memory Usage

| Configuration | GPU Memory | System RAM | Max Sequence Length |
|--------------|------------|------------|-------------------|
| Budget | 14GB | 32GB | 384 tokens |
| RTX 4090 | 24GB | 64GB | 512 tokens |
| A100 80GB | 80GB | 128GB | 1024 tokens |

## Troubleshooting

### Common Issues

1. **Out of Memory**
   ```bash
   # Reduce batch size and sequence length
   python launch_training.py --batch-size 1 --max-length 256
   ```

2. **Docker Issues**
   ```bash
   # Test Docker setup
   python docker_setup.py
   ```

3. **Slow Training**
   ```bash
   # Enable memory monitoring to identify bottlenecks
   python launch_training.py --monitor-memory
   ```

### Memory Pressure

The system automatically detects memory pressure and provides suggestions:
- Reduce batch size
- Enable gradient checkpointing
- Use smaller LoRA rank
- Reduce sequence length

## Advanced Usage

### Custom Reward Function

```python
from reward_scorer import ScoringCriteria, create_reward_function

# Custom scoring weights
criteria = ScoringCriteria(
    correctness=0.5,      # Emphasize correctness
    execution_success=0.3,
    code_quality=0.15,
    output_quality=0.05
)

reward_fn = create_reward_function(model, tokenizer, criteria)
```

### Custom Dataset

```python
from dataset_preparation import CodeTaskDatasetBuilder

builder = CodeTaskDatasetBuilder()
custom_tasks = [
    {"task": "Implement a custom algorithm", "category": "algorithms"},
    # Add more tasks...
]
dataset = builder.create_dataset_from_tasks(custom_tasks)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Acknowledgments

- Microsoft for GPT-OSS-20B model
- Hugging Face for transformers and TRL libraries
- The open source community for various tools and libraries

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{gpt-oss-20b-rl,
  title={GPT-OSS-20B Reinforcement Learning Training},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/gpt-oss-20b-rl}
}
```