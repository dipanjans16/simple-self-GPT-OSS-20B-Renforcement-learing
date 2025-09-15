#!/usr/bin/env python3
"""
Reinforcement Learning Training for GPT-OSS-20B using GRPO
Based on the specifications in RF for GPT-OSS-20B.md

This script implements:
- GRPO (Group Relative Policy Optimization) training
- LLM-based reward scoring of code execution output
- Sandboxed code execution environment
- Memory-optimized configuration for various GPU setups
"""

import os
import json
import logging
import torch
import subprocess
import tempfile
import docker
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig
)
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset, load_dataset
import wandb

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RLTrainingConfig:
    """Configuration for RL training setup"""
    model_name: str = "microsoft/gpt-oss-20b"
    max_length: int = 1024
    batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 1e-5
    num_epochs: int = 3
    warmup_steps: int = 100
    save_steps: int = 500
    logging_steps: int = 10
    output_dir: str = "./gpt-oss-20b-rl-output"

    # Memory optimization settings
    load_in_4bit: bool = True
    use_gradient_checkpointing: bool = True
    use_8bit_optimizer: bool = True

    # LoRA configuration
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1

    # Code execution settings
    execution_timeout: int = 30
    max_code_length: int = 2000
    docker_image: str = "python:3.9-slim"

class CodeExecutor:
    """Handles safe code execution in Docker containers"""

    def __init__(self, config: RLTrainingConfig):
        self.config = config
        self.docker_client = docker.from_env()
        self._setup_docker_image()

    def _setup_docker_image(self):
        """Setup Docker image with necessary dependencies"""
        try:
            self.docker_client.images.get(self.config.docker_image)
            logger.info(f"Docker image {self.config.docker_image} found")
        except docker.errors.ImageNotFound:
            logger.info(f"Pulling Docker image {self.config.docker_image}")
            self.docker_client.images.pull(self.config.docker_image)

    def execute_code(self, code: str) -> Dict[str, Any]:
        """
        Execute code in a sandboxed Docker container

        Args:
            code: Python code to execute

        Returns:
            Dictionary with execution results
        """
        # Create temporary file for code
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name

        try:
            # Run code in Docker container
            container = self.docker_client.containers.run(
                self.config.docker_image,
                f"python {os.path.basename(temp_file)}",
                volumes={os.path.dirname(temp_file): {'bind': '/code', 'mode': 'ro'}},
                working_dir='/code',
                detach=True,
                mem_limit='512m',
                cpu_period=100000,
                cpu_quota=50000  # Limit to 0.5 CPU
            )

            # Wait for execution with timeout
            result = container.wait(timeout=self.config.execution_timeout)

            # Get logs
            stdout = container.logs(stdout=True, stderr=False).decode('utf-8')
            stderr = container.logs(stdout=False, stderr=True).decode('utf-8')

            # Clean up
            container.remove()

            return {
                'exit_code': result['StatusCode'],
                'stdout': stdout,
                'stderr': stderr,
                'executed': True,
                'timeout': False
            }

        except docker.errors.ContainerError as e:
            return {
                'exit_code': e.exit_status,
                'stdout': '',
                'stderr': str(e),
                'executed': False,
                'timeout': False
            }
        except Exception as e:
            return {
                'exit_code': -1,
                'stdout': '',
                'stderr': f"Execution error: {str(e)}",
                'executed': False,
                'timeout': True
            }
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file):
                os.unlink(temp_file)

class LLMRewardScorer:
    """Uses the same LLM to score code execution results"""

    def __init__(self, model, tokenizer, config: RLTrainingConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        # Scoring prompt template
        self.scoring_prompt = """
You are evaluating the quality of a Python code solution and its execution output.

Task: {task}
Generated Code:
```python
{code}
```

Execution Output:
Exit Code: {exit_code}
Standard Output:
{stdout}
Standard Error:
{stderr}

Evaluation Criteria:
1. Correctness: Does the code solve the given task?
2. Execution: Did the code run without errors?
3. Output Quality: Is the output meaningful and correct?
4. Code Quality: Is the code well-structured and readable?

Score the solution on a scale of 0.0 to 1.0, where:
- 1.0: Perfect solution, runs correctly, produces expected output
- 0.8-0.9: Good solution with minor issues
- 0.6-0.7: Acceptable solution but with some problems
- 0.4-0.5: Poor solution with significant issues
- 0.0-0.3: Incorrect or non-functional solution

Provide only the numerical score as a float between 0.0 and 1.0.
Score: """

    def score_code_output(self, task: str, code: str, execution_result: Dict[str, Any]) -> float:
        """
        Score the generated code and its execution output

        Args:
            task: Original programming task
            code: Generated Python code
            execution_result: Result from code execution

        Returns:
            Score between 0.0 and 1.0
        """
        prompt = self.scoring_prompt.format(
            task=task,
            code=code,
            exit_code=execution_result['exit_code'],
            stdout=execution_result['stdout'],
            stderr=execution_result['stderr']
        )

        # Tokenize and generate
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode response
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        ).strip()

        # Extract score
        try:
            score = float(response.split()[0])
            return max(0.0, min(1.0, score))  # Clamp to [0, 1]
        except (ValueError, IndexError):
            logger.warning(f"Could not parse score from response: {response}")
            return 0.0

class GPTCodeRLTrainer:
    """Main trainer class for RL training of GPT-OSS-20B on code generation"""

    def __init__(self, config: RLTrainingConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize components
        self.tokenizer = None
        self.model = None
        self.code_executor = CodeExecutor(config)
        self.reward_scorer = None

        # Setup model and tokenizer
        self._setup_model()
        self._setup_lora()

        # Initialize reward scorer
        self.reward_scorer = LLMRewardScorer(self.model, self.tokenizer, config)

    def _setup_model(self):
        """Setup model and tokenizer with memory optimizations"""
        logger.info("Loading tokenizer and model...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Configure quantization
        if self.config.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            quantization_config = None

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

        if self.config.use_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

    def _setup_lora(self):
        """Setup LoRA configuration"""
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def prepare_dataset(self, dataset_size: int = 1000) -> Dataset:
        """
        Prepare a dataset of coding tasks for RL training

        Args:
            dataset_size: Number of examples to generate

        Returns:
            Dataset with coding tasks
        """
        logger.info(f"Preparing dataset with {dataset_size} examples...")

        # Example coding tasks - in practice, load from a proper dataset
        coding_tasks = [
            "Write a function to calculate the factorial of a number",
            "Create a function to check if a string is a palindrome",
            "Implement a binary search algorithm",
            "Write a function to find the maximum element in a list",
            "Create a function to reverse a string",
            "Implement a function to calculate Fibonacci numbers",
            "Write a function to sort a list using bubble sort",
            "Create a function to find the GCD of two numbers",
            "Implement a function to check if a number is prime",
            "Write a function to merge two sorted lists"
        ]

        # Repeat and expand tasks to reach desired dataset size
        expanded_tasks = []
        for i in range(dataset_size):
            base_task = coding_tasks[i % len(coding_tasks)]
            # Add variation to avoid overfitting
            variation = f" (version {i // len(coding_tasks) + 1})"
            expanded_tasks.append(base_task + variation)

        # Create dataset
        dataset = Dataset.from_dict({
            "query": expanded_tasks,
            "input_ids": []  # Will be filled by tokenizer
        })

        return dataset

    def reward_function(self, query: str, response: str) -> float:
        """
        Custom reward function based on code execution and LLM scoring

        Args:
            query: Original coding task
            response: Generated code response

        Returns:
            Reward score between 0.0 and 1.0
        """
        # Extract code from response (assuming it's wrapped in ```python blocks)
        code = self._extract_code_from_response(response)

        if not code:
            return 0.0

        # Execute code
        execution_result = self.code_executor.execute_code(code)

        # Score with LLM
        score = self.reward_scorer.score_code_output(query, code, execution_result)

        return score

    def _extract_code_from_response(self, response: str) -> str:
        """Extract Python code from model response"""
        # Look for code blocks
        if "```python" in response:
            start = response.find("```python") + 9
            end = response.find("```", start)
            if end != -1:
                return response[start:end].strip()
        elif "```" in response:
            start = response.find("```") + 3
            end = response.find("```", start)
            if end != -1:
                return response[start:end].strip()

        # If no code blocks found, return the whole response
        return response.strip()

    def train(self):
        """Main training loop"""
        logger.info("Starting RL training...")

        # Prepare dataset
        dataset = self.prepare_dataset(1000)

        # Setup training arguments
        training_args = GRPOConfig(
            output_dir=self.config.output_dir,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.num_epochs,
            max_length=self.config.max_length,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            warmup_steps=self.config.warmup_steps,
            optim="adamw_8bit" if self.config.use_8bit_optimizer else "adamw_hf",
            gradient_checkpointing=self.config.use_gradient_checkpointing,
            dataloader_pin_memory=False,
            load_in_4bit=self.config.load_in_4bit,
            bf16=True,
            report_to="wandb"
        )

        # Initialize trainer
        trainer = GRPOTrainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=self.tokenizer,
            reward_function=self.reward_function
        )

        # Start training
        trainer.train()

        # Save final model
        trainer.save_model()
        logger.info(f"Training completed. Model saved to {self.config.output_dir}")

    def monitor_gpu_usage(self):
        """Monitor GPU memory usage"""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                logger.info(f"  Memory Allocated: {torch.cuda.memory_allocated(i)/1024**3:.2f} GB")
                logger.info(f"  Memory Reserved: {torch.cuda.memory_reserved(i)/1024**3:.2f} GB")
                logger.info(f"  Max Memory: {torch.cuda.max_memory_allocated(i)/1024**3:.2f} GB")

def main():
    """Main function to start RL training"""
    # Configuration for RTX 4090 (24GB) - adjust for your hardware
    config = RLTrainingConfig(
        model_name="microsoft/gpt-oss-20b",
        max_length=512,  # Reduced for memory efficiency
        batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1e-5,
        num_epochs=3,
        load_in_4bit=True,
        use_gradient_checkpointing=True,
        use_8bit_optimizer=True,
        lora_r=8,
        lora_alpha=16,
        output_dir="./gpt-oss-20b-rl-output"
    )

    # Initialize wandb
    wandb.init(
        project="gpt-oss-20b-rl",
        config=config.__dict__
    )

    # Create trainer and start training
    trainer = GPTCodeRLTrainer(config)

    # Monitor initial GPU usage
    trainer.monitor_gpu_usage()

    # Start training
    trainer.train()

if __name__ == "__main__":
    main()