"""
LLM integration for thermodynamic reasoning.

This module provides interfaces to use LLMs (like Claude) to guide
the thermodynamic sampling process by scoring reasoning coherence,
proposing next steps, and evaluating goal satisfaction.
"""

import os
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import json


@dataclass
class LLMConfig:
    """Configuration for LLM API access."""
    api_key: Optional[str] = None
    model: str = "claude-sonnet-4-5-20250929"
    max_tokens: int = 1024
    temperature: float = 1.0


class LLMReasoningScorer:
    """
    Uses an LLM to score reasoning coherence and propose improvements.

    This is the bridge between thermodynamic sampling and neural language models:
    - LLM provides semantic understanding and common sense
    - THRML provides structured probabilistic reasoning
    - Together they enable principled reasoning with soft constraints
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize LLM reasoning scorer.

        Args:
            config: LLM configuration (API keys, model, etc.)
        """
        self.config = config or LLMConfig()
        self._client = None

    def _get_client(self):
        """Lazy initialization of API client."""
        if self._client is None:
            try:
                import anthropic
                api_key = self.config.api_key or os.environ.get("ANTHROPIC_API_KEY")
                if api_key:
                    self._client = anthropic.Anthropic(api_key=api_key)
                else:
                    print("Warning: No API key found. Using mock responses.")
                    self._client = "mock"
            except ImportError:
                print("Warning: anthropic package not installed. Using mock responses.")
                self._client = "mock"
        return self._client

    def score_reasoning_step(
        self,
        step_description: str,
        context: List[str],
        problem: str,
    ) -> float:
        """
        Score how reasonable a single reasoning step is in context.

        Args:
            step_description: The reasoning step to evaluate
            context: Previous reasoning steps
            problem: The original problem

        Returns:
            Score (higher = more reasonable), typically log probability
        """
        client = self._get_client()

        if client == "mock":
            # Simple heuristic for demo
            return self._mock_score_step(step_description, context, problem)

        # Real API call
        prompt = f"""Given the problem:
{problem}

And the reasoning so far:
{chr(10).join(f"{i+1}. {s}" for i, s in enumerate(context))}

Rate how reasonable this next step is (0-10):
{step_description}

Respond with just a number."""

        try:
            response = client.messages.create(
                model=self.config.model,
                max_tokens=10,
                messages=[{"role": "user", "content": prompt}]
            )
            score = float(response.content[0].text.strip())
            return score / 10.0  # Normalize to [0, 1]
        except Exception as e:
            print(f"LLM API error: {e}")
            return self._mock_score_step(step_description, context, problem)

    def score_reasoning_chain(
        self,
        chain_descriptions: List[str],
        problem: str,
        goal: str,
    ) -> Dict[str, float]:
        """
        Score an entire reasoning chain holistically.

        Args:
            chain_descriptions: List of reasoning step descriptions
            problem: The original problem
            goal: The goal to achieve

        Returns:
            Dictionary with scores for different aspects
        """
        client = self._get_client()

        if client == "mock":
            return self._mock_score_chain(chain_descriptions, problem, goal)

        prompt = f"""Evaluate this reasoning chain:

Problem: {problem}
Goal: {goal}

Reasoning:
{chr(10).join(f"{i+1}. {s}" for i, s in enumerate(chain_descriptions))}

Rate the following aspects (0-10 each):
1. Logical coherence:
2. Completeness:
3. Efficiency:
4. Correctness:

Respond in JSON format."""

        try:
            response = client.messages.create(
                model=self.config.model,
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}]
            )

            # Parse JSON response
            result = json.loads(response.content[0].text)
            # Normalize to [0, 1]
            return {k: v / 10.0 for k, v in result.items()}
        except Exception as e:
            print(f"LLM API error: {e}")
            return self._mock_score_chain(chain_descriptions, problem, goal)

    def propose_next_steps(
        self,
        context: List[str],
        problem: str,
        thought_space_options: List[str],
        n_proposals: int = 5,
    ) -> List[Tuple[int, float]]:
        """
        Propose the most promising next reasoning steps.

        This is used to guide the Gibbs sampling: instead of uniform proposals,
        we can use LLM-guided proposals that are more likely to be productive.

        Args:
            context: Current reasoning chain
            problem: The problem being solved
            thought_space_options: List of available reasoning step types
            n_proposals: Number of proposals to generate

        Returns:
            List of (step_index, probability) tuples
        """
        client = self._get_client()

        if client == "mock":
            return self._mock_propose_steps(
                context, problem, thought_space_options, n_proposals
            )

        prompt = f"""Given this reasoning so far:

Problem: {problem}

Reasoning:
{chr(10).join(f"{i+1}. {s}" for i, s in enumerate(context))}

Which of these reasoning steps would be most productive next?
{chr(10).join(f"{i}. {s}" for i, s in enumerate(thought_space_options))}

Provide your top {n_proposals} choices with probabilities (summing to 1.0).
Format: index probability
Example: 3 0.4"""

        try:
            response = client.messages.create(
                model=self.config.model,
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}]
            )

            # Parse proposals
            proposals = []
            for line in response.content[0].text.strip().split('\n'):
                parts = line.split()
                if len(parts) >= 2:
                    idx = int(parts[0])
                    prob = float(parts[1])
                    proposals.append((idx, prob))

            # Normalize probabilities
            total_prob = sum(p for _, p in proposals)
            if total_prob > 0:
                proposals = [(idx, p / total_prob) for idx, p in proposals]

            return proposals[:n_proposals]

        except Exception as e:
            print(f"LLM API error: {e}")
            return self._mock_propose_steps(
                context, problem, thought_space_options, n_proposals
            )

    def check_goal_satisfaction(
        self,
        chain_descriptions: List[str],
        problem: str,
        goal: str,
    ) -> Tuple[bool, str]:
        """
        Check if a reasoning chain achieves the goal.

        Args:
            chain_descriptions: The reasoning chain
            problem: Original problem
            goal: Goal to achieve

        Returns:
            (satisfied: bool, explanation: str)
        """
        client = self._get_client()

        if client == "mock":
            # Simple heuristic
            has_conclusion = any("conclude" in s.lower() for s in chain_descriptions)
            return (
                has_conclusion,
                "Chain reaches conclusion" if has_conclusion else "No conclusion reached"
            )

        prompt = f"""Does this reasoning achieve the goal?

Problem: {problem}
Goal: {goal}

Reasoning:
{chr(10).join(f"{i+1}. {s}" for i, s in enumerate(chain_descriptions))}

Answer with "Yes" or "No" and a brief explanation."""

        try:
            response = client.messages.create(
                model=self.config.model,
                max_tokens=100,
                messages=[{"role": "user", "content": prompt}]
            )

            text = response.content[0].text.strip()
            satisfied = text.lower().startswith("yes")
            return (satisfied, text)

        except Exception as e:
            print(f"LLM API error: {e}")
            return (False, f"Error: {e}")

    # Mock implementations for testing without API access
    def _mock_score_step(self, step: str, context: List[str], problem: str) -> float:
        """Simple heuristic scoring for testing."""
        score = 0.5  # Base score

        # Prefer certain words/patterns
        good_words = ["therefore", "thus", "because", "given", "assume", "prove"]
        for word in good_words:
            if word in step.lower():
                score += 0.1

        # Penalize very short or very long steps
        if len(step) < 10 or len(step) > 200:
            score -= 0.2

        return max(0.0, min(1.0, score))

    def _mock_score_chain(
        self, chain: List[str], problem: str, goal: str
    ) -> Dict[str, float]:
        """Simple heuristic chain scoring."""
        return {
            "logical_coherence": 0.7,
            "completeness": 0.6 if len(chain) >= 3 else 0.3,
            "efficiency": 0.8 if len(chain) <= 10 else 0.5,
            "correctness": 0.65,
        }

    def _mock_propose_steps(
        self,
        context: List[str],
        problem: str,
        options: List[str],
        n: int,
    ) -> List[Tuple[int, float]]:
        """Simple heuristic step proposals."""
        # Prefer steps that haven't been used yet
        used_steps = set(context)
        unused = [(i, opt) for i, opt in enumerate(options) if opt not in used_steps]

        if len(unused) >= n:
            proposals = unused[:n]
        else:
            proposals = unused + [(i, opt) for i, opt in enumerate(options)][:n - len(unused)]

        # Assign decreasing probabilities
        total = sum(range(1, len(proposals) + 1))
        return [
            (idx, (len(proposals) - i) / total)
            for i, (idx, _) in enumerate(proposals)
        ]


def demo_llm_integration():
    """Demonstrate LLM integration for reasoning guidance."""
    print("=" * 70)
    print("LLM-GUIDED REASONING DEMONSTRATION")
    print("=" * 70)

    scorer = LLMReasoningScorer()

    problem = "All humans are mortal. Socrates is human. Prove that Socrates is mortal."
    goal = "Prove Socrates is mortal"

    thought_options = [
        "Identify the premises",
        "Apply modus ponens",
        "Consider contrapositive",
        "Conclude the proof",
    ]

    print(f"\nProblem: {problem}")
    print(f"Goal: {goal}\n")

    # Simulate a reasoning process
    context = []

    for step_num in range(4):
        print(f"Step {step_num + 1}:")
        print(f"  Context: {context}")

        # Get LLM proposals
        proposals = scorer.propose_next_steps(
            context=context,
            problem=problem,
            thought_space_options=thought_options,
            n_proposals=3,
        )

        print(f"  LLM proposes:")
        for idx, prob in proposals:
            print(f"    {prob:.2f}: {thought_options[idx]}")

        # Take the top proposal
        if proposals:
            top_idx, _ = proposals[0]
            chosen_step = thought_options[top_idx]
            context.append(chosen_step)

            # Score this step
            score = scorer.score_reasoning_step(chosen_step, context[:-1], problem)
            print(f"  Chose: {chosen_step} (score: {score:.2f})")
        print()

    # Final evaluation
    print("Final reasoning chain:")
    for i, step in enumerate(context):
        print(f"  {i+1}. {step}")

    satisfied, explanation = scorer.check_goal_satisfaction(context, problem, goal)
    print(f"\nGoal satisfied: {satisfied}")
    print(f"Explanation: {explanation}")

    chain_scores = scorer.score_reasoning_chain(context, problem, goal)
    print(f"\nChain quality metrics:")
    for metric, score in chain_scores.items():
        print(f"  {metric}: {score:.2f}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    demo_llm_integration()
