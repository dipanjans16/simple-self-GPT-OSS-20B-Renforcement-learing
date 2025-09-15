#!/usr/bin/env python3
"""
Dataset preparation for GPT-OSS-20B code generation RL training
"""

import json
import logging
from typing import List, Dict, Any, Optional
from datasets import Dataset, load_dataset
from pathlib import Path
import random

logger = logging.getLogger(__name__)

class CodeTaskDatasetBuilder:
    """Build datasets for code generation RL training"""

    def __init__(self, output_dir: str = "./datasets"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def create_basic_programming_tasks(self, num_tasks: int = 1000) -> List[Dict[str, str]]:
        """Create basic programming tasks for training"""

        # Basic programming task templates
        task_templates = [
            # Algorithmic problems
            {
                "category": "algorithms",
                "tasks": [
                    "Write a function to implement binary search on a sorted list",
                    "Create a function to find the longest common subsequence of two strings",
                    "Implement a function to solve the Tower of Hanoi problem",
                    "Write a function to find the shortest path in a graph using Dijkstra's algorithm",
                    "Create a function to implement merge sort",
                    "Write a function to implement quick sort",
                    "Implement a function to find all permutations of a string",
                    "Create a function to solve the knapsack problem using dynamic programming",
                    "Write a function to implement breadth-first search on a graph",
                    "Implement a function to find the maximum subarray sum (Kadane's algorithm)"
                ]
            },
            # Data structures
            {
                "category": "data_structures",
                "tasks": [
                    "Implement a stack class with push, pop, and peek methods",
                    "Create a queue class using two stacks",
                    "Implement a binary search tree with insert, delete, and search methods",
                    "Create a hash table class with collision handling",
                    "Implement a linked list class with insert, delete, and find methods",
                    "Create a priority queue using a heap",
                    "Implement a trie data structure for string storage",
                    "Create a graph class with adjacency list representation",
                    "Implement a circular buffer with fixed size",
                    "Create a disjoint set (union-find) data structure"
                ]
            },
            # String manipulation
            {
                "category": "strings",
                "tasks": [
                    "Write a function to check if a string is a palindrome",
                    "Create a function to find all anagrams in a list of words",
                    "Implement a function to compress a string using run-length encoding",
                    "Write a function to find the first non-repeating character in a string",
                    "Create a function to reverse words in a sentence",
                    "Implement a function to check if two strings are rotations of each other",
                    "Write a function to find the longest palindromic substring",
                    "Create a function to convert a string to title case",
                    "Implement a function to remove duplicate characters from a string",
                    "Write a function to find all substrings of a given string"
                ]
            },
            # Mathematical problems
            {
                "category": "math",
                "tasks": [
                    "Write a function to calculate the factorial of a number",
                    "Create a function to find the nth Fibonacci number",
                    "Implement a function to check if a number is prime",
                    "Write a function to find the greatest common divisor of two numbers",
                    "Create a function to calculate the power of a number using fast exponentiation",
                    "Implement a function to find all prime numbers up to n (Sieve of Eratosthenes)",
                    "Write a function to solve quadratic equations",
                    "Create a function to calculate combinations (nCr)",
                    "Implement a function to find the square root using Newton's method",
                    "Write a function to convert between different number bases"
                ]
            },
            # Array/List operations
            {
                "category": "arrays",
                "tasks": [
                    "Write a function to find the maximum element in an array",
                    "Create a function to rotate an array by k positions",
                    "Implement a function to find pairs in an array that sum to a target",
                    "Write a function to merge two sorted arrays",
                    "Create a function to find the intersection of two arrays",
                    "Implement a function to remove duplicates from a sorted array",
                    "Write a function to find the kth largest element in an array",
                    "Create a function to rearrange array elements alternately",
                    "Implement a function to find the majority element in an array",
                    "Write a function to find the missing number in a sequence"
                ]
            },
            # File and I/O operations
            {
                "category": "file_io",
                "tasks": [
                    "Write a function to read a CSV file and return data as a list of dictionaries",
                    "Create a function to write data to a JSON file",
                    "Implement a function to count lines, words, and characters in a text file",
                    "Write a function to find and replace text in a file",
                    "Create a function to merge multiple text files into one",
                    "Implement a function to backup files with timestamp",
                    "Write a function to parse log files and extract error messages",
                    "Create a function to compress and decompress files",
                    "Implement a function to monitor file changes in a directory",
                    "Write a function to compare two files and find differences"
                ]
            },
            # Web scraping and APIs
            {
                "category": "web",
                "tasks": [
                    "Write a function to make HTTP GET requests and handle errors",
                    "Create a function to parse HTML and extract specific tags",
                    "Implement a function to download images from URLs",
                    "Write a function to scrape data from a webpage table",
                    "Create a function to interact with REST APIs",
                    "Implement a function to handle JSON API responses",
                    "Write a function to create simple web server endpoints",
                    "Create a function to validate email addresses using regex",
                    "Implement a function to parse XML data",
                    "Write a function to handle rate limiting in API calls"
                ]
            },
            # Object-oriented programming
            {
                "category": "oop",
                "tasks": [
                    "Create a class hierarchy for geometric shapes with area calculation",
                    "Implement a banking system with Account, SavingsAccount, and CheckingAccount classes",
                    "Design a library management system with Book, Library, and Member classes",
                    "Create a vehicle rental system with different vehicle types",
                    "Implement a simple game using classes (e.g., Tic-tac-toe, Connect Four)",
                    "Design a student management system with inheritance",
                    "Create a shopping cart system with product categories",
                    "Implement a file system simulator with directories and files",
                    "Design an employee management system with different employee types",
                    "Create a simple social media system with users and posts"
                ]
            }
        ]

        # Generate tasks
        tasks = []
        for _ in range(num_tasks):
            category = random.choice(task_templates)
            task = random.choice(category["tasks"])

            # Add some variation to avoid exact duplicates
            variations = [
                task,
                f"{task} and include error handling",
                f"{task} with input validation",
                f"{task} and add unit tests",
                f"{task} using recursion",
                f"{task} using iteration",
                f"{task} optimized for performance",
                f"{task} with detailed comments"
            ]

            selected_task = random.choice(variations)

            tasks.append({
                "task": selected_task,
                "category": category["category"],
                "difficulty": self._assess_difficulty(selected_task)
            })

        return tasks

    def _assess_difficulty(self, task: str) -> str:
        """Assess task difficulty based on keywords"""
        easy_keywords = ["calculate", "find maximum", "check if", "reverse", "count"]
        medium_keywords = ["implement", "create class", "sort", "search", "validate"]
        hard_keywords = ["optimize", "algorithm", "dynamic programming", "graph", "system"]

        task_lower = task.lower()

        if any(keyword in task_lower for keyword in hard_keywords):
            return "hard"
        elif any(keyword in task_lower for keyword in medium_keywords):
            return "medium"
        else:
            return "easy"

    def load_existing_datasets(self) -> List[Dict[str, str]]:
        """Load existing code datasets for training"""
        tasks = []

        try:
            # Load CodeSearchNet dataset (Python subset)
            logger.info("Loading CodeSearchNet dataset...")
            dataset = load_dataset("code_search_net", "python", split="train[:1000]")

            for example in dataset:
                if example['func_name'] and example['docstring']:
                    # Create task from docstring
                    task_description = f"Write a Python function named '{example['func_name']}' that {example['docstring']}"
                    tasks.append({
                        "task": task_description,
                        "category": "real_world",
                        "difficulty": "medium",
                        "reference_code": example['code']
                    })

        except Exception as e:
            logger.warning(f"Could not load CodeSearchNet dataset: {e}")

        try:
            # Load HumanEval dataset
            logger.info("Loading HumanEval dataset...")
            dataset = load_dataset("openai_humaneval", split="test")

            for example in dataset:
                tasks.append({
                    "task": example['prompt'].strip(),
                    "category": "humaneval",
                    "difficulty": "medium",
                    "test_cases": example.get('test', ''),
                    "entry_point": example.get('entry_point', '')
                })

        except Exception as e:
            logger.warning(f"Could not load HumanEval dataset: {e}")

        return tasks

    def create_comprehensive_dataset(self,
                                   num_basic_tasks: int = 2000,
                                   include_existing: bool = True,
                                   save_to_file: bool = True) -> Dataset:
        """Create a comprehensive dataset for RL training"""

        logger.info("Creating comprehensive code generation dataset...")

        all_tasks = []

        # Add basic programming tasks
        basic_tasks = self.create_basic_programming_tasks(num_basic_tasks)
        all_tasks.extend(basic_tasks)

        # Add existing datasets
        if include_existing:
            existing_tasks = self.load_existing_datasets()
            all_tasks.extend(existing_tasks)

        # Shuffle tasks
        random.shuffle(all_tasks)

        logger.info(f"Created dataset with {len(all_tasks)} tasks")

        # Create Dataset object
        dataset_dict = {
            "query": [task["task"] for task in all_tasks],
            "category": [task.get("category", "unknown") for task in all_tasks],
            "difficulty": [task.get("difficulty", "medium") for task in all_tasks],
        }

        # Add optional fields
        for key in ["reference_code", "test_cases", "entry_point"]:
            if any(key in task for task in all_tasks):
                dataset_dict[key] = [task.get(key, "") for task in all_tasks]

        dataset = Dataset.from_dict(dataset_dict)

        # Save to file
        if save_to_file:
            output_file = self.output_dir / "code_generation_rl_dataset.json"
            with open(output_file, 'w') as f:
                json.dump(all_tasks, f, indent=2)
            logger.info(f"Dataset saved to {output_file}")

            # Also save as Hugging Face dataset
            dataset.save_to_disk(str(self.output_dir / "code_generation_rl_dataset_hf"))

        return dataset

    def create_evaluation_dataset(self, num_tasks: int = 200) -> Dataset:
        """Create a smaller evaluation dataset"""

        logger.info("Creating evaluation dataset...")

        # Use a subset of HumanEval and basic tasks
        eval_tasks = []

        # Add some challenging basic tasks
        basic_tasks = self.create_basic_programming_tasks(num_tasks // 2)
        hard_tasks = [task for task in basic_tasks if task["difficulty"] == "hard"]
        eval_tasks.extend(hard_tasks[:num_tasks // 4])

        medium_tasks = [task for task in basic_tasks if task["difficulty"] == "medium"]
        eval_tasks.extend(medium_tasks[:num_tasks // 4])

        # Add HumanEval tasks
        try:
            humaneval_tasks = self.load_existing_datasets()
            humaneval_only = [task for task in humaneval_tasks if task.get("category") == "humaneval"]
            eval_tasks.extend(humaneval_only[:num_tasks // 2])
        except Exception as e:
            logger.warning(f"Could not load HumanEval for evaluation: {e}")

        # Ensure we have the requested number of tasks
        while len(eval_tasks) < num_tasks:
            additional_tasks = self.create_basic_programming_tasks(num_tasks - len(eval_tasks))
            eval_tasks.extend(additional_tasks)

        eval_tasks = eval_tasks[:num_tasks]

        # Create dataset
        dataset_dict = {
            "query": [task["task"] for task in eval_tasks],
            "category": [task.get("category", "unknown") for task in eval_tasks],
            "difficulty": [task.get("difficulty", "medium") for task in eval_tasks],
        }

        dataset = Dataset.from_dict(dataset_dict)

        # Save evaluation dataset
        output_file = self.output_dir / "code_generation_eval_dataset.json"
        with open(output_file, 'w') as f:
            json.dump(eval_tasks, f, indent=2)

        dataset.save_to_disk(str(self.output_dir / "code_generation_eval_dataset_hf"))
        logger.info(f"Evaluation dataset saved with {len(eval_tasks)} tasks")

        return dataset

def prepare_datasets_for_training(output_dir: str = "./datasets",
                                num_train_tasks: int = 2000,
                                num_eval_tasks: int = 200) -> tuple[Dataset, Dataset]:
    """
    Prepare training and evaluation datasets

    Args:
        output_dir: Directory to save datasets
        num_train_tasks: Number of training tasks
        num_eval_tasks: Number of evaluation tasks

    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    builder = CodeTaskDatasetBuilder(output_dir)

    # Create training dataset
    train_dataset = builder.create_comprehensive_dataset(
        num_basic_tasks=num_train_tasks,
        include_existing=True,
        save_to_file=True
    )

    # Create evaluation dataset
    eval_dataset = builder.create_evaluation_dataset(num_eval_tasks)

    logger.info(f"Datasets prepared: {len(train_dataset)} training, {len(eval_dataset)} evaluation")

    return train_dataset, eval_dataset

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Prepare datasets
    train_ds, eval_ds = prepare_datasets_for_training(
        output_dir="./datasets",
        num_train_tasks=1000,  # Smaller for testing
        num_eval_tasks=100
    )

    print(f"Training dataset: {len(train_ds)} examples")
    print(f"Evaluation dataset: {len(eval_ds)} examples")

    # Show some examples
    print("\nTraining examples:")
    for i in range(min(3, len(train_ds))):
        print(f"{i+1}. {train_ds[i]['query']}")
        print(f"   Category: {train_ds[i]['category']}, Difficulty: {train_ds[i]['difficulty']}")

    print("\nEvaluation examples:")
    for i in range(min(3, len(eval_ds))):
        print(f"{i+1}. {eval_ds[i]['query']}")
        print(f"   Category: {eval_ds[i]['category']}, Difficulty: {eval_ds[i]['difficulty']}")