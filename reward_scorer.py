#!/usr/bin/env python3
"""
Advanced reward scoring system for GPT-OSS-20B code generation RL training
"""

import torch
import re
import ast
import logging
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)

@dataclass
class ScoringCriteria:
    """Weights for different scoring criteria"""
    correctness: float = 0.4
    execution_success: float = 0.3
    code_quality: float = 0.2
    output_quality: float = 0.1

class AdvancedRewardScorer:
    """
    Advanced reward scoring system that evaluates:
    1. Code correctness and functionality
    2. Execution success
    3. Code quality (syntax, style, efficiency)
    4. Output quality and relevance
    """

    def __init__(self, model, tokenizer, criteria: ScoringCriteria = None):
        self.model = model
        self.tokenizer = tokenizer
        self.criteria = criteria or ScoringCriteria()

        # Template prompts for different scoring aspects
        self.setup_scoring_prompts()

    def setup_scoring_prompts(self):
        """Setup prompt templates for different scoring aspects"""

        self.correctness_prompt = """
Evaluate if this Python code correctly solves the given task.

Task: {task}

Code:
```python
{code}
```

Execution Result:
- Exit Code: {exit_code}
- Output: {output}
- Errors: {errors}

Rate the correctness on a scale of 0.0 to 1.0 where:
- 1.0: Perfectly solves the task with correct logic
- 0.8: Mostly correct with minor logical issues
- 0.6: Partially correct but missing key functionality
- 0.4: Attempts the task but with significant errors
- 0.2: Minimal attempt, mostly incorrect
- 0.0: Completely incorrect or doesn't address the task

Correctness Score: """

        self.quality_prompt = """
Evaluate the quality of this Python code in terms of syntax, style, and efficiency.

Code:
```python
{code}
```

Consider:
- Syntax correctness
- Code readability and style
- Variable naming
- Code efficiency
- Proper use of Python idioms
- Error handling

Rate the quality on a scale of 0.0 to 1.0 where:
- 1.0: Excellent code quality, follows best practices
- 0.8: Good quality with minor style issues
- 0.6: Acceptable quality but could be improved
- 0.4: Poor quality with several issues
- 0.2: Very poor quality, difficult to read
- 0.0: Syntax errors or completely unreadable

Quality Score: """

        self.output_prompt = """
Evaluate the quality and relevance of the code's output for the given task.

Task: {task}
Expected behavior: The code should produce output that demonstrates it correctly solves the task.

Actual Output:
{output}

Error Messages:
{errors}

Rate the output quality on a scale of 0.0 to 1.0 where:
- 1.0: Perfect output, clearly demonstrates task completion
- 0.8: Good output with minor issues
- 0.6: Acceptable output but lacks clarity
- 0.4: Poor output, doesn't clearly show task completion
- 0.2: Minimal or confusing output
- 0.0: No output or completely wrong output

Output Score: """

    def score_code_comprehensive(self, task: str, code: str, execution_result: Dict[str, Any]) -> Dict[str, float]:
        """
        Comprehensive scoring of code across multiple dimensions

        Args:
            task: Original programming task
            code: Generated Python code
            execution_result: Result from code execution

        Returns:
            Dictionary with individual scores and total score
        """
        scores = {}

        # 1. Execution success score (binary but weighted)
        execution_score = 1.0 if execution_result['exit_code'] == 0 else 0.0
        if execution_result.get('timeout', False):
            execution_score = 0.0
        elif execution_result['exit_code'] != 0 and execution_result['stderr']:
            # Partial credit for syntax errors vs runtime errors
            if 'SyntaxError' in execution_result['stderr']:
                execution_score = 0.0
            else:
                execution_score = 0.3  # Runtime error but valid syntax

        scores['execution'] = execution_score

        # 2. Static code analysis score
        static_score = self._analyze_code_statically(code)
        scores['static_analysis'] = static_score

        # 3. LLM-based correctness score
        correctness_score = self._get_llm_score(
            self.correctness_prompt.format(
                task=task,
                code=code,
                exit_code=execution_result['exit_code'],
                output=execution_result['stdout'][:500],  # Limit output length
                errors=execution_result['stderr'][:200]
            )
        )
        scores['correctness'] = correctness_score

        # 4. LLM-based code quality score
        quality_score = self._get_llm_score(
            self.quality_prompt.format(code=code)
        )
        scores['quality'] = quality_score

        # 5. LLM-based output quality score
        output_score = self._get_llm_score(
            self.output_prompt.format(
                task=task,
                output=execution_result['stdout'][:500],
                errors=execution_result['stderr'][:200]
            )
        )
        scores['output'] = output_score

        # 6. Calculate weighted total score
        total_score = (
            scores['correctness'] * self.criteria.correctness +
            scores['execution'] * self.criteria.execution_success +
            scores['quality'] * self.criteria.code_quality +
            scores['output'] * self.criteria.output_quality
        )

        scores['total'] = max(0.0, min(1.0, total_score))

        return scores

    def _analyze_code_statically(self, code: str) -> float:
        """
        Perform static analysis of code for basic quality metrics

        Args:
            code: Python code to analyze

        Returns:
            Score between 0.0 and 1.0 based on static analysis
        """
        score = 1.0

        try:
            # Parse the code to check syntax
            tree = ast.parse(code)

            # Basic metrics
            metrics = {
                'has_functions': False,
                'has_classes': False,
                'has_docstrings': False,
                'has_comments': False,
                'line_count': len(code.split('\n')),
                'complexity': 0
            }

            # Analyze AST
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    metrics['has_functions'] = True
                    if ast.get_docstring(node):
                        metrics['has_docstrings'] = True

                elif isinstance(node, ast.ClassDef):
                    metrics['has_classes'] = True
                    if ast.get_docstring(node):
                        metrics['has_docstrings'] = True

                elif isinstance(node, (ast.If, ast.For, ast.While, ast.Try)):
                    metrics['complexity'] += 1

            # Check for comments
            if '#' in code:
                metrics['has_comments'] = True

            # Scoring logic
            if metrics['line_count'] > 200:
                score *= 0.9  # Penalize very long code

            if metrics['complexity'] > 10:
                score *= 0.9  # Penalize overly complex code

            # Reward good practices
            if metrics['has_functions']:
                score *= 1.1
            if metrics['has_docstrings']:
                score *= 1.05
            if metrics['has_comments']:
                score *= 1.03

        except SyntaxError:
            score = 0.2  # Major penalty for syntax errors
        except Exception:
            score = 0.5  # Some penalty for other parsing issues

        return max(0.0, min(1.0, score))

    def _get_llm_score(self, prompt: str) -> float:
        """
        Get score from LLM using the provided prompt

        Args:
            prompt: Scoring prompt

        Returns:
            Score between 0.0 and 1.0
        """
        try:
            # Tokenize prompt
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048  # Reasonable length for scoring prompts
            ).to(self.model.device)

            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,  # Short response expected
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            # Decode response
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()

            # Extract score using regex
            score_match = re.search(r'(\d+\.?\d*)', response)
            if score_match:
                score = float(score_match.group(1))
                # Handle different score ranges (0-1, 0-10, 0-100)
                if score > 10:
                    score = score / 100.0
                elif score > 1:
                    score = score / 10.0
                return max(0.0, min(1.0, score))
            else:
                logger.warning(f"Could not extract score from response: {response}")
                return 0.5  # Default middle score

        except Exception as e:
            logger.error(f"Error getting LLM score: {e}")
            return 0.5

    def score_with_detailed_feedback(self, task: str, code: str, execution_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Score code and provide detailed feedback

        Args:
            task: Original programming task
            code: Generated Python code
            execution_result: Result from code execution

        Returns:
            Dictionary with scores and feedback
        """
        scores = self.score_code_comprehensive(task, code, execution_result)

        # Generate feedback based on scores
        feedback = {
            'overall_score': scores['total'],
            'component_scores': {
                'correctness': scores['correctness'],
                'execution': scores['execution'],
                'quality': scores['quality'],
                'output': scores['output'],
                'static_analysis': scores['static_analysis']
            },
            'feedback': self._generate_feedback(scores, execution_result),
            'recommendations': self._generate_recommendations(scores, code, execution_result)
        }

        return feedback

    def _generate_feedback(self, scores: Dict[str, float], execution_result: Dict[str, Any]) -> str:
        """Generate human-readable feedback based on scores"""
        feedback_parts = []

        if scores['execution'] < 0.5:
            if execution_result.get('timeout'):
                feedback_parts.append("Code execution timed out.")
            elif execution_result['exit_code'] != 0:
                feedback_parts.append("Code failed to execute successfully.")

        if scores['correctness'] < 0.6:
            feedback_parts.append("Code doesn't correctly solve the given task.")

        if scores['quality'] < 0.6:
            feedback_parts.append("Code quality could be improved (style, readability).")

        if scores['output'] < 0.6:
            feedback_parts.append("Code output doesn't clearly demonstrate task completion.")

        if not feedback_parts:
            feedback_parts.append("Good solution overall!")

        return " ".join(feedback_parts)

    def _generate_recommendations(self, scores: Dict[str, float], code: str, execution_result: Dict[str, Any]) -> List[str]:
        """Generate improvement recommendations"""
        recommendations = []

        if scores['execution'] < 0.5:
            recommendations.append("Fix execution errors before improving other aspects")

        if scores['correctness'] < 0.7:
            recommendations.append("Review the task requirements and ensure logic is correct")

        if scores['quality'] < 0.7:
            recommendations.append("Improve code style and readability")

        if len(code.split('\n')) > 100:
            recommendations.append("Consider breaking down into smaller functions")

        if 'print' not in code and scores['output'] < 0.8:
            recommendations.append("Add print statements to show results")

        return recommendations

def create_reward_function(model, tokenizer, criteria: ScoringCriteria = None):
    """
    Create a reward function for RL training

    Args:
        model: The language model
        tokenizer: The tokenizer
        criteria: Scoring criteria weights

    Returns:
        Reward function for use in RL training
    """
    scorer = AdvancedRewardScorer(model, tokenizer, criteria)

    def reward_function(query: str, response: str, execution_result: Dict[str, Any]) -> float:
        """
        Reward function for RL training

        Args:
            query: Original task
            response: Generated response
            execution_result: Code execution result

        Returns:
            Reward score between 0.0 and 1.0
        """
        # Extract code from response
        code = extract_code_from_response(response)
        if not code:
            return 0.0

        # Get comprehensive score
        scores = scorer.score_code_comprehensive(query, code, execution_result)
        return scores['total']

    return reward_function

def extract_code_from_response(response: str) -> str:
    """Extract Python code from model response"""
    # Look for code blocks
    patterns = [
        r'```python\n(.*?)\n```',
        r'```\n(.*?)\n```',
        r'```python(.*?)```',
        r'```(.*?)```'
    ]

    for pattern in patterns:
        match = re.search(pattern, response, re.DOTALL)
        if match:
            return match.group(1).strip()

    # If no code blocks found, look for function definitions
    if 'def ' in response:
        lines = response.split('\n')
        code_lines = []
        in_code = False

        for line in lines:
            if 'def ' in line or 'class ' in line or in_code:
                in_code = True
                code_lines.append(line)
            elif in_code and line.strip() == '':
                code_lines.append(line)
            elif in_code and not line.startswith(' ') and not line.startswith('\t'):
                break

        if code_lines:
            return '\n'.join(code_lines).strip()

    # Last resort: return the whole response if it looks like code
    if any(keyword in response for keyword in ['def ', 'import ', 'print(', 'return ']):
        return response.strip()

    return ""

if __name__ == "__main__":
    # Test the scoring system
    logging.basicConfig(level=logging.INFO)

    # Example usage
    test_task = "Write a function to calculate factorial"
    test_code = """
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

result = factorial(5)
print(f"Factorial of 5 is {result}")
"""
    test_execution = {
        'exit_code': 0,
        'stdout': 'Factorial of 5 is 120\n',
        'stderr': '',
        'executed': True,
        'timeout': False
    }

    print("Reward scorer components created successfully!")
    print(f"Test code:\n{test_code}")
    print(f"Test execution result: {test_execution}")