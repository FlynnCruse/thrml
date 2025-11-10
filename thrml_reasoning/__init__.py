"""
THRML-based Thermodynamic Reasoning and Planning

This module implements parallel multi-path reasoning using block Gibbs sampling
and energy-based planning as described in the thermodynamic reasoning framework.
"""

from .thermodynamic_reasoning import (
    ThermodynamicReasoner,
    ReasoningChainPGM,
    ThoughtSpace,
)
from .energy_functions import (
    LLMCoherenceFactor,
    ConsistencyFactor,
    GoalFactor,
)

__all__ = [
    "ThermodynamicReasoner",
    "ReasoningChainPGM",
    "ThoughtSpace",
    "LLMCoherenceFactor",
    "ConsistencyFactor",
    "GoalFactor",
]
