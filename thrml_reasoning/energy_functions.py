"""
Energy functions for thermodynamic reasoning.

This module defines the energy landscape that shapes the reasoning process.
Lower energy = better reasoning chains.

Energy = E_llm + E_consistency + E_goal + E_path

Where:
- E_llm: LLM-based semantic coherence (unary + pairwise)
- E_consistency: Logical consistency violations (hard constraints)
- E_goal: Distance from goal state
- E_path: Path cost (prefer concise, well-structured reasoning)
"""

from typing import List, Sequence, Optional, Callable
import jax.numpy as jnp
from jaxtyping import Array


class LLMCoherenceFactor:
    """
    Factor that uses LLM to score semantic coherence of reasoning steps.

    This implements the unary potentials: How reasonable is each individual step?
    And pairwise potentials: How well do adjacent steps flow together?

    In the full implementation, this would query an LLM API.
    For the prototype, we use a simplified scoring function.
    """

    def __init__(
        self,
        thought_space,
        llm_scorer: Optional[Callable] = None,
    ):
        """
        Initialize LLM coherence factor.

        Args:
            thought_space: The thought space for interpreting node values
            llm_scorer: Optional custom LLM scoring function
        """
        self.thought_space = thought_space
        self.llm_scorer = llm_scorer or self._default_scorer

    def _default_scorer(self, step_indices: List[int], context: str = "") -> float:
        """
        Default scoring function (simplified for prototype).

        In production, this would:
        1. Convert step indices to text via thought_space
        2. Query LLM with: "Rate the coherence of this reasoning: ..."
        3. Return log probability or reasonableness score

        For now, we use a simple heuristic based on reasoning patterns.
        """
        if not step_indices:
            return 0.0

        # Heuristic: Good reasoning often starts with understanding,
        # proceeds through logical steps, and concludes
        score = 0.0

        # Reward starting with premise identification (indices 0-1)
        if step_indices[0] in [0, 1]:
            score -= 1.0  # Lower energy = better

        # Reward ending with conclusion (index 11)
        if step_indices[-1] == 11:
            score -= 1.0

        # Penalty for repetition
        if len(set(step_indices)) < len(step_indices) * 0.7:
            score += 2.0  # Higher energy = worse

        # Reward logical flow (certain steps should follow others)
        logical_sequences = [
            [0, 2], [0, 3], [1, 2], [1, 3],  # Premise → Inference
            [2, 11], [3, 11],  # Inference → Conclusion
        ]

        for i in range(len(step_indices) - 1):
            pair = [step_indices[i], step_indices[i + 1]]
            if pair in logical_sequences:
                score -= 0.5

        return score


class ConsistencyFactor:
    """
    Factor that enforces logical consistency.

    This implements hard constraints: certain reasoning patterns are invalid
    and should have infinite energy (probability 0).

    Examples:
    - Can't conclude before establishing premises
    - Can't use modus tollens without a conditional
    - Certain logical moves require specific prior steps
    """

    def __init__(
        self,
        thought_space,
        constraints: Optional[List[Callable]] = None,
    ):
        """
        Initialize consistency factor.

        Args:
            thought_space: The thought space for interpreting node values
            constraints: Optional list of constraint checking functions
        """
        self.thought_space = thought_space
        self.constraints = constraints or self._default_constraints()

    def _default_constraints(self) -> List[Callable]:
        """
        Default logical consistency constraints.

        Each constraint is a function that takes a reasoning chain
        and returns a penalty (0 = satisfied, large positive = violated).
        """
        constraints = []

        # Constraint 1: Must identify premises before conclusion
        def premise_before_conclusion(chain: List[int]) -> float:
            has_premise = any(idx in [0, 1] for idx in chain)
            has_conclusion = 11 in chain

            if has_conclusion and not has_premise:
                return 1e10  # Infinite energy = impossible

            # If conclusion appears, it should be near the end
            if has_conclusion:
                conclusion_pos = chain.index(11)
                if conclusion_pos < len(chain) * 0.5:
                    return 5.0  # High energy = bad

            return 0.0

        constraints.append(premise_before_conclusion)

        # Constraint 2: Logical inference rules require setup
        def inference_requires_setup(chain: List[int]) -> float:
            penalty = 0.0

            # Modus ponens (idx 2) should come after premises
            if 2 in chain:
                mp_pos = chain.index(2)
                has_prior_premise = any(idx in [0, 1] for idx in chain[:mp_pos])
                if not has_prior_premise:
                    penalty += 3.0

            # Modus tollens (idx 3) similarly
            if 3 in chain:
                mt_pos = chain.index(3)
                has_prior_premise = any(idx in [0, 1] for idx in chain[:mt_pos])
                if not has_prior_premise:
                    penalty += 3.0

            return penalty

        constraints.append(inference_requires_setup)

        # Constraint 3: Avoid redundant steps
        def avoid_redundancy(chain: List[int]) -> float:
            # Penalize immediate repetition
            penalty = 0.0
            for i in range(len(chain) - 1):
                if chain[i] == chain[i + 1]:
                    penalty += 2.0
            return penalty

        constraints.append(avoid_redundancy)

        return constraints

    def evaluate(self, chain: List[int]) -> float:
        """
        Evaluate all constraints on a reasoning chain.

        Args:
            chain: Sequence of thought indices

        Returns:
            Total energy penalty from constraint violations
        """
        total_penalty = 0.0
        for constraint in self.constraints:
            total_penalty += constraint(chain)
        return total_penalty


class GoalFactor:
    """
    Factor that measures distance from goal state.

    This implements the "objective function" - how well does the reasoning
    chain achieve the desired goal?

    For logical reasoning: Does it prove the target conclusion?
    For planning: Does it reach the target state?
    """

    def __init__(
        self,
        thought_space,
        goal_description: str,
        goal_checker: Optional[Callable] = None,
    ):
        """
        Initialize goal factor.

        Args:
            thought_space: The thought space
            goal_description: Text description of the goal
            goal_checker: Optional custom goal checking function
        """
        self.thought_space = thought_space
        self.goal_description = goal_description
        self.goal_checker = goal_checker or self._default_goal_checker

    def _default_goal_checker(self, chain: List[int]) -> float:
        """
        Default goal checking (simplified).

        In production, this would:
        1. Check if the reasoning chain achieves the stated goal
        2. Use LLM to verify correctness
        3. Return distance metric

        For prototype: Check if chain ends with conclusion step.
        """
        # Must reach conclusion
        if 11 not in chain:  # Conclusion step
            return 10.0  # High energy = far from goal

        # Conclusion should be at the end
        conclusion_pos = chain.index(11)
        if conclusion_pos != len(chain) - 1:
            return 2.0

        # Check if we have a complete reasoning arc
        has_premises = any(idx in [0, 1] for idx in chain)
        has_inference = any(idx in [2, 3, 4, 5, 6, 7, 8, 9, 10] for idx in chain)

        if not (has_premises and has_inference):
            return 5.0

        return 0.0  # Goal achieved!

    def evaluate(self, chain: List[int]) -> float:
        """Evaluate goal satisfaction."""
        return self.goal_checker(chain)


def compute_total_energy(
    chain: List[int],
    thought_space,
    goal_description: str,
    llm_weight: float = 1.0,
    consistency_weight: float = 1.0,
    goal_weight: float = 1.0,
) -> float:
    """
    Compute the total energy of a reasoning chain.

    This is the master energy function that combines all factors:
    E_total = λ_llm * E_llm + λ_cons * E_consistency + λ_goal * E_goal

    Lower energy = better reasoning chain.

    Args:
        chain: Sequence of reasoning step indices
        thought_space: The thought space
        goal_description: Description of the goal
        llm_weight: Weight for LLM coherence term
        consistency_weight: Weight for consistency constraints
        goal_weight: Weight for goal satisfaction

    Returns:
        Total energy (scalar)
    """
    # Create factors (simplified for prototype)
    # In production, these would be proper THRML factors with full integration

    # LLM coherence energy
    llm_factor = LLMCoherenceFactor(thought_space)
    E_llm = llm_factor._default_scorer(chain)

    # Consistency energy
    consistency_factor = ConsistencyFactor(thought_space)
    E_consistency = consistency_factor.evaluate(chain)

    # Goal energy
    goal_factor = GoalFactor(thought_space, goal_description)
    E_goal = goal_factor.evaluate(chain)

    # Total energy
    E_total = (
        llm_weight * E_llm +
        consistency_weight * E_consistency +
        goal_weight * E_goal
    )

    return E_total


def demo_energy_functions():
    """Demonstrate the energy functions on example reasoning chains."""
    from thermodynamic_reasoning import ThoughtSpace

    print("=" * 70)
    print("ENERGY FUNCTION DEMONSTRATION")
    print("=" * 70)

    thought_space = ThoughtSpace.create_logic_thought_space()

    # Example reasoning chains
    chains = {
        "Good chain": [0, 1, 2, 10, 11],  # Premises → Modus ponens → Transitivity → Conclude
        "Bad chain (no premises)": [2, 11],  # Jump straight to inference
        "Bad chain (no conclusion)": [0, 1, 2, 10],  # Never conclude
        "Mediocre chain": [0, 2, 9, 11],  # OK but could be better
        "Redundant chain": [0, 0, 1, 1, 11],  # Repetitive
    }

    print("\nEvaluating reasoning chains:\n")

    for name, chain in chains.items():
        print(f"{name}:")
        print(f"  Steps: {[thought_space.decode_thought(i) for i in chain]}")

        energy = compute_total_energy(
            chain=chain,
            thought_space=thought_space,
            goal_description="Prove the conclusion",
        )

        print(f"  Total Energy: {energy:.2f}")
        print(f"  Quality: {'✓ Good' if energy < 5.0 else '✗ Needs improvement'}")
        print()

    print("=" * 70)
    print("Lower energy = better reasoning")
    print("Block Gibbs sampling will find low-energy reasoning chains")
    print("=" * 70)


if __name__ == "__main__":
    demo_energy_functions()
