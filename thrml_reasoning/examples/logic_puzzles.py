"""
Logic puzzle benchmarks for thermodynamic reasoning.

This module contains various logic puzzles to test the reasoning system:
- Simple modus ponens
- Syllogisms
- Contrapositive reasoning
- Multi-step deductions
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class LogicPuzzle:
    """A logic puzzle with premises, goal, and solution."""
    name: str
    premises: List[str]
    goal: str
    expected_steps: List[str]
    difficulty: str  # "easy", "medium", "hard"


# Collection of logic puzzles
PUZZLES = [
    LogicPuzzle(
        name="Classic Socrates",
        premises=[
            "All humans are mortal",
            "Socrates is human",
        ],
        goal="Prove that Socrates is mortal",
        expected_steps=[
            "Identify the premises",
            "Identify the conclusion to prove",
            "Apply modus ponens (A→B, A ⊢ B)",
            "Conclude the proof",
        ],
        difficulty="easy",
    ),

    LogicPuzzle(
        name="Contrapositive",
        premises=[
            "If it rains, the ground is wet",
            "The ground is not wet",
        ],
        goal="Prove that it is not raining",
        expected_steps=[
            "Identify the premises",
            "Identify the conclusion to prove",
            "Consider contrapositive (A→B ≡ ¬B→¬A)",
            "Apply modus tollens (A→B, ¬B ⊢ ¬A)",
            "Conclude the proof",
        ],
        difficulty="easy",
    ),

    LogicPuzzle(
        name="Chain of Inference",
        premises=[
            "If X then Y",
            "If Y then Z",
            "X is true",
        ],
        goal="Prove that Z is true",
        expected_steps=[
            "Identify the premises",
            "Identify the conclusion to prove",
            "Apply modus ponens to get Y",
            "Apply transitivity",
            "Apply modus ponens to get Z",
            "Conclude the proof",
        ],
        difficulty="medium",
    ),

    LogicPuzzle(
        name="Disjunctive Syllogism",
        premises=[
            "Either A or B is true",
            "A is false",
        ],
        goal="Prove that B is true",
        expected_steps=[
            "Identify the premises",
            "Identify the conclusion to prove",
            "Apply disjunctive syllogism (A∨B, ¬A ⊢ B)",
            "Conclude the proof",
        ],
        difficulty="easy",
    ),

    LogicPuzzle(
        name="Universal Instantiation",
        premises=[
            "All birds can fly",
            "Tweety is a bird",
        ],
        goal="Prove that Tweety can fly",
        expected_steps=[
            "Identify the premises",
            "Use universal instantiation",
            "Apply modus ponens",
            "Conclude the proof",
        ],
        difficulty="easy",
    ),

    LogicPuzzle(
        name="Proof by Contradiction Setup",
        premises=[
            "If P then Q",
            "Not Q",
            "We want to prove not P",
        ],
        goal="Set up a proof by contradiction",
        expected_steps=[
            "Identify the premises",
            "Identify the conclusion to prove",
            "Check for contradiction",
            "Apply modus tollens (A→B, ¬B ⊢ ¬A)",
            "Conclude the proof",
        ],
        difficulty="medium",
    ),

    LogicPuzzle(
        name="Case Analysis",
        premises=[
            "X is either positive or negative",
            "If X is positive, then P",
            "If X is negative, then P",
        ],
        goal="Prove that P is true",
        expected_steps=[
            "Identify the premises",
            "Perform case analysis",
            "Apply conjunction (A, B ⊢ A∧B)",
            "Conclude the proof",
        ],
        difficulty="medium",
    ),

    LogicPuzzle(
        name="Multi-Step Deduction",
        premises=[
            "All Greeks are human",
            "All humans are mortal",
            "Socrates is Greek",
        ],
        goal="Prove that Socrates is mortal",
        expected_steps=[
            "Identify the premises",
            "Identify the conclusion to prove",
            "Use universal instantiation",
            "Apply transitivity",
            "Apply modus ponens",
            "Conclude the proof",
        ],
        difficulty="hard",
    ),
]


def get_puzzle(name: str) -> Optional[LogicPuzzle]:
    """Get a puzzle by name."""
    for puzzle in PUZZLES:
        if puzzle.name == name:
            return puzzle
    return None


def get_puzzles_by_difficulty(difficulty: str) -> List[LogicPuzzle]:
    """Get all puzzles of a given difficulty."""
    return [p for p in PUZZLES if p.difficulty == difficulty]


def print_puzzle(puzzle: LogicPuzzle):
    """Pretty print a logic puzzle."""
    print(f"\nPuzzle: {puzzle.name} ({puzzle.difficulty})")
    print("=" * 60)
    print("Premises:")
    for i, premise in enumerate(puzzle.premises, 1):
        print(f"  {i}. {premise}")
    print(f"\nGoal: {puzzle.goal}")
    print(f"\nExpected reasoning steps: {len(puzzle.expected_steps)}")
    for i, step in enumerate(puzzle.expected_steps, 1):
        print(f"  {i}. {step}")
    print("=" * 60)


def demo_puzzles():
    """Display all available puzzles."""
    print("=" * 70)
    print("LOGIC PUZZLE BENCHMARK SUITE")
    print("=" * 70)

    for difficulty in ["easy", "medium", "hard"]:
        puzzles = get_puzzles_by_difficulty(difficulty)
        print(f"\n{difficulty.upper()} puzzles ({len(puzzles)}):")
        for puzzle in puzzles:
            print(f"  - {puzzle.name}: {len(puzzle.premises)} premises, "
                  f"{len(puzzle.expected_steps)} expected steps")

    print("\n" + "=" * 70)
    print("Total puzzles:", len(PUZZLES))
    print("=" * 70)

    # Show detailed view of first puzzle
    print("\nExample puzzle:")
    print_puzzle(PUZZLES[0])


if __name__ == "__main__":
    demo_puzzles()
