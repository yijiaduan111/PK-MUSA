"""Prompt rendering helpers for strategy portfolios."""

from __future__ import annotations

from typing import Any

from .schema import StrategyPortfolio


def strategy_portfolio_to_prompt_dict(
    portfolio: StrategyPortfolio | None,
    max_strategies: int | None = None,
    *,
    include_anchor_targets: bool = True,
) -> dict[str, Any] | None:
    if portfolio is None or not portfolio.enabled or not portfolio.strategies:
        return None
    limit = max_strategies or portfolio.max_strategies
    strategies = []
    for strategy in portfolio.strategies[:limit]:
        item = {
            "strategy_id": strategy.strategy_id,
            "intent": strategy.intent,
            "summary": strategy.summary,
            "focus_areas": strategy.focus_areas[:6],
            "implementation_hints": strategy.implementation_hints[:6],
            "expected_gain": strategy.expected_gain,
            "risk_notes": strategy.risk_notes[:5],
            "memory_methods": strategy.memory_methods[:3],
            "mutation_axes": strategy.mutation_axes[:4],
            "forbidden_patterns": strategy.forbidden_patterns[:4],
            "source_models": strategy.source_models,
            "model_scores": strategy.model_scores,
        }
        if include_anchor_targets:
            item["target_anchors"] = strategy.target_anchors[:6]
        strategies.append(item)
    return {
        "mode": portfolio.mode,
        "deliberation_round": portfolio.deliberation_round,
        "providers": list(portfolio.providers),
        "strategy_ids": [item["strategy_id"] for item in strategies],
        "strategies": strategies,
        "proposal_errors": portfolio.proposal_errors,
        "review_errors": portfolio.review_errors,
    }
