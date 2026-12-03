"""Strategy: base + army -> BattlePlan (LLM via 9Router, fallback rule-based)."""

from .planner import LLMStrategy
from .rules import rule_based_plan

__all__ = ["LLMStrategy", "rule_based_plan"]
