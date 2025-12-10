"""
simple_eval.py

Simple evaluation script for Dafny verification.
Runs test examples and computes basic success metrics.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import Counter
import argparse
import time
from datetime import datetime

# You'll need to import your actual modules
# from your_model import load_model, generate_response
# from verification_task import build_reward_function


@dataclass
class TestResult:
    """Result for a single test example."""
    id: str
    prompt: str
    response: str
    verification_success: bool
    compilation_success: bool
    json_valid: bool
    format_valid: bool
    no_assume: bool
    no_deletion: bool
    total_reward: float
    reason: str = ""  # Why it failed if it did


class SimpleEvaluator:
    """Simple evaluator that runs test cases and computes metrics."""
    
    def __init__(self, model, tokenizer, reward_function, test_data_path: Path):
        self.model = model
        self.tokenizer = tokenizer
        self.reward_function = reward_function
        self.test_data = self.load_test_data(test_data_path)
        self.results: List[TestResult] = []
    
    def load_test_data(self, path: Path) -> List[Dict]:
        """Load test examples from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and 'test_examples' in data:
            return data['test_examples']
        else:
            print(f"Unknown data format in {path}")
            return []
    
    def extract_json(self, response: str) -> Tuple[bool, Optional[str]]:
        """Extract JSON from response."""
        try:
            match = re.search(r'<json>\s*(.*?)\s*</json>', response, re.DOTALL)
            if match:
                json_content = match.group(1).strip()
                # Quick validation
                json.loads(json_content)  # Will raise if invalid
                return True, json_content
            return False, None
        except:
            return False, None
    
    def evaluate_single(self, example: Dict, example_id: int) -> TestResult:
        """Evaluate a single test example."""
        prompt = example['prompt']
        metadata = example.get('metadata', {})
        
        try:
            # Generate response (you'll need to implement this part)
            # For now, using placeholder
            response = self.generate_response(prompt)
            
            # Get reward
            reward_output = self.reward_function(prompt, response, metadata)
            reward_components = reward_output.metadata
            
            # Extract results from reward components
            verification = reward_components.get('verification', 0) >= 0.9
            compilation = reward_components.get('compilation', 0) >= 0.9
            format_valid = reward_components.get('format', 0) >= 0.1
            no_assume = reward_components.get('assume', 0) >= 0.9
            no_deletion = reward_components.get('deletion', 0) >= 0.9
            
            # Check JSON validity
            json_valid, _ = self.extract_json(response)
            
            # Determine failure reason if not verified
            reason = ""
            if not verification:
                if not json_valid:
                    reason = "Invalid JSON format"
                elif not format_valid:
                    reason = "Invalid format"
                elif not compilation:
                    reason = "Failed to compile"
                else:
                    reason = "Failed to verify"
            
            return TestResult(
                id=f"test_{example_id}",
                prompt=prompt[:100] + "..." if len(prompt) > 100 else prompt,
                response=response[:200] + "..." if len(response) > 200 else response,
                verification_success=verification,
                compilation_success=compilation,
                json_valid=json_valid,
                format_valid=format_valid,
                no_assume=no_assume,
                no_deletion=no_deletion,
                total_reward=reward_output.reward,
                reason=reason
            )
            
        except Exception as e:
            print(f"Error evaluating example {example_id}: {e}")
            return TestResult(
                id=f"test_{example_id}",
                prompt=prompt[:100] + "..." if len(prompt) > 100 else prompt,
                response="ERROR",
                verification_success=False,
                compilation_success=False,
                json_valid=False,
                format_valid=False,
                no_assume=False,
                no_deletion=False,
                total_reward=0.0,
                reason=f"Evaluation error: {str(e)}"
            )
    
    def generate_response(self, prompt: str) -> str:
        """Generate response from model."""
        # TODO: Implement actual generation
        # Placeholder - replace with your actual generation code
        return "<think>Placeholder reasoning</think><json>[{\"line\": 1, \"content\": \"requires x > 0\"}]</json>"
    
    def run_evaluation(self, max_examples: int = None) -> None:
        """Run evaluation on all test examples."""
        print(f"Running evaluation on {len(self.test_data)} examples...")
        print("-" * 80)
        
        start_time = time.time()
        
        examples_to_run = self.test_data[:max_examples] if max_examples else self.test_data
        
        for i, example in enumerate(examples_to_run):
            print(f"\rEvaluating example {i+1}/{len(examples_to_run)}...", end="", flush=True)
            result = self.evaluate_single(example, i)
            self.results.append(result)
        
        print(f"\rEvaluation completed in {time.time() - start_time:.2f}s")
    
    def print_summary(self) -> None:
        """Print simple summary of results."""
        if not self.results:
            print("No results to display")
            return
        
        total = len(self.results)
        verified = sum(1 for r in self.results if r.verification_success)
        compiled = sum(1 for r in self.results if r.compilation_success)
        json_valid = sum(1 for r in self.results if r.json_valid)
        format_valid = sum(1 for r in self.results if r.format_valid)
        no_assume = sum(1 for r in self.results if r.no_assume)
        no_deletion = sum(1 for r in self.results if r.no_deletion)
        
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS SUMMARY")
        print("=" * 80)
        print(f"Total examples: {total}")
        print(f"Verified successfully: {verified}/{total} ({verified/total:.1%})")
        print(f"Compiled successfully: {compiled}/{total} ({compiled/total:.1%})")
        print(f"Valid JSON format: {json_valid}/{total} ({json_valid/total:.1%})")
        print(f"Valid overall format: {format_valid}/{total} ({format_valid/total:.1%})")
        print(f"No new assume statements: {no_assume}/{total} ({no_assume/total:.1%})")
        print(f"No code deletion: {no_deletion}/{total} ({no_deletion/total:.1%})")
        
        # Average reward
        avg_reward = sum(r.total_reward for r in self.results) / total if total > 0 else 0
        print(f"Average reward: {avg_reward:.3f}")
        
        # Failure reasons
        failures = [r for r in self.results if not r.verification_success]
        if failures:
            print(f"\nFAILURE ANALYSIS ({len(failures)} failures):")
            reasons = Counter([r.reason for r in failures])
            for reason, count in reasons.most_common():
                print(f"  {reason}: {count} ({count/len(failures):.1%})")
    
    def save_results(self, output_path: Path) -> None:
        """Save results to JSON file."""
        results_dict = {
            'timestamp': datetime.now().isoformat(),
            'total_examples': len(self.results),
            'verified': sum(1 for r in self.results if r.verification_success),
            'compiled': sum(1 for r in self.results if r.compilation_success),
            'results': [r.__dict__ for r in self.results]
        }
        
        with open(output_path, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Dafny verification model")
    parser.add_argument("--test-data", type=Path, required=True,
                       help="Path to test data JSON file")
    parser.add_argument("--dafny-binary", type=Path, required=True,
                       help="Path to Dafny binary")
    parser.add_argument("--model-checkpoint", type=Path, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--max-examples", type=int, default=None,
                       help="Maximum number of examples to evaluate")
    parser.add_argument("--output", type=Path, default=Path("results.json"),
                       help="Output file for results")
    
    args = parser.parse_args()
    
    print("Loading model and components...")
    
    # TODO: Load your actual model
    # model = load_model(args.model_checkpoint)
    # tokenizer = load_tokenizer()
    
    # TODO: Load reward function
    # reward_function = build_reward_function(args.dafny_binary)
    
    # For now, create placeholders
    model = None
    tokenizer = None
    
    # Create evaluator
    evaluator = SimpleEvaluator(
        model=model,
        tokenizer=tokenizer,
        reward_function=lambda p, r, m: type('obj', (object,), {
            'reward': 1.0,
            'metadata': {
                'verification': 1.0,
                'compilation': 1.0,
                'format': 1.0,
                'assume': 1.0,
                'deletion': 1.0
            }
        })(),
        test_data_path=args.test_data
    )
    
    # Run evaluation
    evaluator.run_evaluation(max_examples=args.max_examples)
    
    # Print summary
    evaluator.print_summary()
    
    # Save results
    evaluator.save_results(args.output)


if __name__ == "__main__":
    main()