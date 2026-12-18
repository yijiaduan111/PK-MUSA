from __future__ import annotations

import json
import unittest
from unittest import mock

from src.deliberation.runner import (
    MultiModelDeliberationRunner,
    _proposal_payload,
    _proposal_system_prompt,
)
from src.deliberation.schema import DeliberationStrategy, StrategyPortfolio
from src.models import (
    AgentContext,
    EvaluationResult,
    NodeSnapshot,
    PlanProposal,
    RunResult,
    SearchNode,
    StarkConfig,
    TaskSpec,
)
from src.cli import _build_musa_deliberation_runner, _build_parser
from src.phases import run_two_phase
from src.providers.openai_provider import OpenAICompatibleConfig, OpenAICompatibleProvider


def task_spec(*, full_source: bool = True) -> TaskSpec:
    return TaskSpec(
        name="kb-musa-full-source-test",
        description="A whole-module candidate may be rewritten.",
        source_code="class ModelNew:\n    pass\n",
        reference_code="class Model:\n    pass\n",
        function_name="forward",
        reference_function_name="forward",
        test_cases=[],
        benchmark_cases=[],
        benchmark_family="kb_musa",
        backend="musa",
        level=1,
        problem_id=19,
        candidate_edit_mode="full_source" if full_source else "anchors",
    )


class ScriptedTextProvider:
    def __init__(self, name: str):
        self.name = name
        self.calls = []

    def generate_text(self, system_prompt, user_payload, temperature, purpose):
        self.calls.append((system_prompt, user_payload, temperature, purpose))
        if purpose == "deliberation_propose":
            return json.dumps({"strategies": [{
                "intent": f"strategy-{self.name}",
                "summary": "Fuse useful work and reduce intermediate traffic.",
                "focus_areas": ["host wrapper", "device data movement"],
                "implementation_hints": ["keep official semantics"],
                "expected_gain": "lower measured runtime",
                "risk_notes": ["check output ordering"],
                "score": 4,
            }]})
        return json.dumps({"scores": []})


class FullSourceDeliberationTests(unittest.TestCase):
    def test_real_provider_transport_is_used_by_deliberation(self):
        provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
        runner = MultiModelDeliberationRunner({"model-a": provider})
        replies = [
            {"choices": [{"message": {"content": json.dumps({"strategies": [{
                "intent": "fuse", "summary": "reduce traffic", "score": 4,
                "focus_areas": ["device data movement"],
            }]})}}]},
            {"choices": [{"message": {"content": '{"scores": []}'}}]},
        ]
        with mock.patch.object(provider, "_post_json", side_effect=replies) as post:
            portfolio = runner.run(task_spec(), StarkConfig(max_attempts=5))
        self.assertTrue(portfolio.enabled)
        self.assertEqual(len(portfolio.strategies), 1)
        self.assertEqual(post.call_count, 2)
        self.assertTrue(all(e.status != "error" for e in runner.last_events))

    def test_claude_explicit_endpoint_uses_native_transport(self):
        from src.providers.claude_provider import ClaudeCompatibleProvider
        source = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
        with mock.patch.dict("os.environ", {"CLAUDE_BASE_URL": "https://native.invalid"}):
            runner = _build_musa_deliberation_runner(source, "gpt-a,claude-opus-5,deepseek-a")
        claude = runner.providers["claude-opus-5"]
        self.assertIsInstance(claude, ClaudeCompatibleProvider)
        self.assertEqual(claude._messages_endpoint(), "https://native.invalid/v1/messages")
        self.assertEqual(runner.providers["gpt-a"].config.base_url, source.config.base_url)
        with mock.patch.object(claude, "_post_json", return_value={}) as post:
            claude._messages_request("system", {"request": "test"}, 0.1)
        self.assertNotIn("temperature", post.call_args.args[1])

    def test_cli_deliberation_factory_reuses_endpoint_and_bounds_wait(self):
        source = OpenAICompatibleProvider(OpenAICompatibleConfig(
            api_key="test", base_url="https://relay.invalid/v1", model="planner",
            timeout_seconds=20, max_retries=2, retry_backoff_seconds=0.5,
        ))
        runner = _build_musa_deliberation_runner(source, "model-a,model-b,model-c")
        self.assertEqual(list(runner.providers), ["model-a", "model-b", "model-c"])
        self.assertTrue(all(p.config.base_url == source.config.base_url for p in runner.providers.values()))
        self.assertEqual(runner.phase_timeout_seconds, 55.5)
        runner.close()
        with self.assertRaisesRegex(ValueError, "exactly three distinct"):
            _build_musa_deliberation_runner(source, "model-a,model-a,model-c")

    def test_cli_exposes_deliberation_and_phase_two_as_opt_in_flags(self):
        args = _build_parser().parse_args([
            "run-kb-musa", "--kb-root", "/tmp/kb", "--reference-audit-manifest", "/tmp/audit.json",
            "--expected-kb-source-sha256", "a" * 64, "--expected-audit-sha256", "b" * 64,
            "--level", "1", "--problem-id", "19", "--output-dir", "/tmp/out",
            "--cache-root", "/tmp/cache", "--judge-python", "/usr/bin/python3",
            "--expected-runner-sha256", "c" * 64, "--expected-candidate-eval-sha256", "d" * 64,
            "--max-attempts", "5", "--candidate-edit-mode", "full_source", "--deliberation",
            "--deliberation-models", "model-a,model-b,model-c", "--phase-two-split-attempts", "2",
        ])
        self.assertTrue(args.deliberation)
        self.assertEqual(args.deliberation_models, "model-a,model-b,model-c")
        self.assertEqual(args.phase_two_split_attempts, 2)
        self.assertEqual(args.candidate_edit_mode, "full_source")

    def test_deliberation_uses_advisory_focus_areas_without_anchor_contract(self):
        task = task_spec()
        models = {name: ScriptedTextProvider(name) for name in ("model-a", "model-b", "model-c")}
        runner = MultiModelDeliberationRunner(models, max_strategies=6, strategies_per_model=1)
        portfolio = runner.run(task, StarkConfig(max_attempts=5))

        self.assertTrue(portfolio.enabled)
        self.assertEqual(len(portfolio.strategies), 3)
        self.assertTrue(all(not item.target_anchors for item in portfolio.strategies))
        self.assertEqual(portfolio.strategies[0].focus_areas, ["host wrapper", "device data movement"])
        self.assertEqual(len(runner.last_events), 12)
        for provider in models.values():
            self.assertEqual([call[3] for call in provider.calls], ["deliberation_propose", "deliberation_review"])
            proposal_system, proposal_payload, _, _ = provider.calls[0]
            self.assertIn("never frozen regions or edit boundaries", proposal_system.lower())
            self.assertEqual(proposal_payload["candidate_edit_mode"], "full_source")
            self.assertEqual(proposal_payload["edit_scope"], "complete_candidate_module")
            self.assertNotIn("available_anchors", proposal_payload)
            self.assertNotIn("grounded_regions", proposal_payload)
            reviewed = provider.calls[1][1]["strategy_portfolio"]["strategies"][0]
            self.assertNotIn("target_anchors", reviewed)

        task.strategy_portfolio = portfolio
        provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
        snapshot = NodeSnapshot(
            node_id="root", parent_id=None, depth=0, score=None, status="correct",
            plan_strategy_name=None, failure_type=None, child_count=0, origin="root",
            selected_count=0, runtime=None, latest_failure_stage=None,
        )
        node = SearchNode(node_id="root", parent_id=None, depth=0, code=task.source_code, origin="root")
        context = AgentContext(role="plan", current=snapshot, root=snapshot)
        with mock.patch.object(provider, "_chat_json_object", return_value={
            "strategy_name": "plan", "strategy_summary": "Use the full module context.",
            "expected_gain": "measured improvement",
        }) as call:
            proposal = provider.propose_plan(task, node, context)
        self.assertEqual(proposal.anchor_edits, [])
        metadata = call.call_args.kwargs["user_payload"]["task_metadata"]
        self.assertNotIn("target_anchors", metadata["strategy_portfolio"]["strategies"][0])
        self.assertIn("focus_areas", metadata["strategy_portfolio"]["strategies"][0])

        with mock.patch.object(provider, "_chat", return_value="class ModelNew:\n    pass\n") as call:
            provider.generate_code(task, node, proposal, context)
        self.assertIn("freely rewriting any part", call.call_args.kwargs["system_prompt"])
        self.assertIn("strategy_portfolio", call.call_args.kwargs["user_payload"]["task_metadata"])
        self.assertNotIn("available_anchors", call.call_args.kwargs["user_payload"])

    def test_anchor_mode_keeps_original_deliberation_schema(self):
        task = task_spec(full_source=False)
        prompt = _proposal_system_prompt(2, task)
        payload = _proposal_payload(task, "model-a", 2)
        self.assertIn("Use only provided anchors", prompt)
        self.assertIn("available_anchors", payload)
        self.assertIn("grounded_regions", payload)
        self.assertNotIn("edit_scope", payload)


def run_result(task: TaskSpec, *, candidate: bool) -> RunResult:
    root = SearchNode(
        node_id="root", parent_id=None, depth=0, code=task.source_code, origin="root",
        compile_ok=True, correct=True,
    )
    nodes = {"root": root}
    best_id = "root"
    if candidate:
        node = SearchNode(
            node_id="n1", parent_id="root", depth=1,
            code="class ModelNew:\n    # validated phase-one candidate\n    pass\n",
            origin="plan_code", compile_ok=True, correct=True,
            runtime=1.0, score=1.0,
        )
        nodes["n1"] = node
        best_id = "n1"
    return RunResult(
        task_name=task.name,
        config=StarkConfig(max_attempts=4),
        best_node_id=best_id,
        leaderboard=[best_id] if candidate else [],
        nodes=nodes,
        selection_history=[],
        stats={},
    )


class FullSourcePhaseTwoTests(unittest.TestCase):
    def test_reroot_preserves_full_source_policy_and_strategy_portfolio(self):
        task = task_spec()
        task.strategy_portfolio = StrategyPortfolio(
            enabled=True,
            strategies=[DeliberationStrategy(
                strategy_id="strategy_01", intent="fuse", summary="Fuse adjacent work.",
                focus_areas=["device memory traffic"],
            )],
        )
        first = run_result(task, candidate=True)
        second = run_result(task, candidate=True)
        config = StarkConfig(max_attempts=4)
        with mock.patch("src.phases.musa.run_workflow", side_effect=[first, second]) as run:
            phases = run_two_phase(task, config, object(), object(), workflow="stark", split_attempts=2)

        self.assertEqual(phases.transition["status"], "rerooted")
        self.assertEqual(phases.transition["phase2_root"]["source_node_id"], "n1")
        self.assertTrue(phases.transition["phase2_root"]["validated_correct"])
        self.assertEqual(run.call_count, 2)
        phase1_task, phase1_config = run.call_args_list[0].args[:2]
        phase2_task, phase2_config = run.call_args_list[1].args[:2]
        self.assertIs(phase1_task, task)
        self.assertEqual(phase1_config.max_attempts, 2)
        self.assertTrue(phase2_task.allows_full_source)
        self.assertEqual(phase2_task.source_code, first.nodes["n1"].code)
        self.assertIs(phase2_task.strategy_portfolio, task.strategy_portfolio)
        self.assertEqual(phase2_task.phase_transition["status"], "rerooted")
        self.assertEqual(phase2_config.max_attempts, 2)

    def test_failed_phase_one_spends_remaining_budget_without_claiming_reroot(self):
        task = task_spec()
        first = run_result(task, candidate=False)
        with mock.patch("src.phases.musa.run_workflow", return_value=first) as run:
            phases = run_two_phase(task, StarkConfig(max_attempts=4), object(), object(),
                                   workflow="stark", split_attempts=2)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(phases.transition["status"], "restarted_no_validated_seed")
        self.assertEqual(phases.transition["unused_attempts"], 0)
        self.assertEqual(run.call_args.args[0].source_code, task.source_code)
        self.assertIs(phases.result, first)


if __name__ == "__main__":
    unittest.main()
