"""Reporter agent: generates plain-English summary, recommendations, and model card."""

from __future__ import annotations

from agents.base import Agent
from core.report import build_model_card, build_template_summary
from core.schemas import ReporterDecision, RunState


class ReporterAgent(Agent):
    name = "Reporter"

    def run(self, state: RunState) -> None:
        state.model_card = build_model_card(state)
        fallback_summary, fallback_recs = build_template_summary(state)

        llm_decision = self.ask_llm(
            state,
            system_prompt=(
                "Write a clear, concise plain-English summary (3-5 sentences) of this ML run for a "
                "data scientist, plus up to 4 concrete next-step recommendations. "
                "Use only the exact metrics and findings provided."
            ),
            payload={
                "problem": state.problem[:500],
                "target": state.target,
                "task": state.task,
                "split_strategy": state.split_strategy,
                "best_model": state.best_model,
                "metric_name": state.metric_name,
                "test_score": state.test_score,
                "baseline_test_score": state.baseline_test_score,
                "n_features": len(state.features),
                "n_dropped": len(state.dropped),
                "blocked_columns": state.blocked,
                "audit_summary": [
                    {"column": f.column, "check": f.check, "severity": f.severity, "action": f.action_label}
                    for f in state.audit_findings
                ],
                "insights": state.insights,
            },
            schema=ReporterDecision,
        )

        if llm_decision and llm_decision.summary.strip():
            state.summary = llm_decision.summary.strip()
            state.recommendations = llm_decision.recommendations or fallback_recs
            reason = llm_decision.reason or "LLM generated plain-English report summary."
        else:
            state.summary = fallback_summary
            state.recommendations = fallback_recs
            reason = "Rule-based template summary generated from verified metrics and audit findings."

        self.log(
            state,
            decision="Compiled final report, model card, and recommendations.",
            reason=reason,
        )
