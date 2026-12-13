"""Regression checks for the independent benchmark bridge (no API/device use)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.cli import _build_parser
from src.core.workflow import _evaluate_debug, _evaluate_plan_code
from src.evaluation.kb_musa_revision import benchmark_source_sha256, verify_source_pin
from src.evaluation.kb_musa_judge import _child_environment
from src.models import AgentContext, NodeSnapshot, PlanProposal, SearchNode, TaskSpec
from src.providers.openai_provider import (
    OpenAICompatibleConfig, OpenAICompatibleProvider, _kb_musa_failure_logs, _task_metadata, _task_prompt_suffix,
)


class BenchmarkPinTests(unittest.TestCase):
    def test_source_pin_changes_with_module_content_and_addition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("docs/task_manifest.json", "scripts/evaluate_musa_candidate.py",
                         "src/kernelbench/eval.py", "KernelBench/level1/1_task.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original")
            digest = benchmark_source_sha256(root)
            self.assertEqual(verify_source_pin(root, "sha256:" + digest), "sha256:" + digest)
            (root / "src/kernelbench/eval.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_source_pin(root, "sha256:" + digest)
            digest = benchmark_source_sha256(root)
            (root / "src/kernelbench/new.py").write_text("new")
            self.assertNotEqual(digest, benchmark_source_sha256(root))

    def test_child_environment_scrubs_api_credentials(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret", "RELAY_TOKEN": "secret",
                                     "OPENAI_BASE_URL": "private", "MUSA_HOME": "/sdk"}):
            env = _child_environment(Path("/benchmark"))
        for name in ("OPENAI_API_KEY", "RELAY_TOKEN", "OPENAI_BASE_URL"):
            self.assertNotIn(name, env)
        self.assertEqual(env["MUSA_HOME"], "/sdk")
        self.assertEqual(env["PYTHONPATH"], "/benchmark/src")


class FeedbackTests(unittest.TestCase):
    def test_four_roles_receive_specific_error_without_api_calls(self):
        code = "# <<<IMPROVE:body>>>\nx = 1\n# <<<END_IMPROVE>>>\n"
        task = TaskSpec("test", "test", code, code, "forward", "forward", [], [],
                        benchmark_family="kb_musa", backend="musa")
        message = "kb_musa_official_failure_message: tiling is not used; missing MUSA_FUNCTIONS"
        node = SearchNode("root", None, 0, code, "root", logs=[message],
                          latest_failure_stage="compile", node_status="compile_fail")
        snap = NodeSnapshot("root", None, 0, None, "compile_fail", None, None,
                            0, "root", 0, None, "compile")
        context = AgentContext("code", snap, snap)
        proposal = PlanProposal("repair", "repair", [], "correct")
        provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
        provider._chat = Mock(return_value=code)
        provider._chat_json_object = Mock(return_value={
            "strategy_name": "repair", "strategy_summary": "repair",
            "expected_gain": "correct", "anchor_edits": [], "code": code,
        })
        for operation, method in (
            (lambda: provider.propose_plan(task, node, context), "_chat_json_object"),
            (lambda: provider.generate_code(task, node, proposal, context), "_chat"),
            (lambda: provider.debug_code(task, node, context), "_chat"),
            (lambda: provider.generate_search_candidate(task, node, context), "_chat_json_object"),
        ):
            operation()
            payload = getattr(provider, method).call_args.kwargs["user_payload"]
            self.assertEqual(payload["failure_logs"], [message])
        node.logs = ["x" * 10000 for _ in range(20)]
        logs = _kb_musa_failure_logs(node)
        self.assertLessEqual(len(logs), 12)
        self.assertLessEqual(sum(map(len, logs)), 6000)
        node.logs = [message, "stdout_tail: " + "x" * 10000, "stderr_tail: " + "y" * 10000]
        logs = _kb_musa_failure_logs(node)
        self.assertIn(message, logs)
        self.assertLessEqual(sum(map(len, logs)), 6000)
        node.correct = True
        self.assertEqual(_kb_musa_failure_logs(node), [])


class FullSourceModeTests(unittest.TestCase):
    def test_full_source_policy_bypasses_anchor_normalization_for_code_and_debug(self):
        source = "class ModelNew:\n    pass\n"
        task = TaskSpec(
            "test", "test", source, source, "ModelNew", "Model", [], [],
            benchmark_family="kb_musa", backend="musa", candidate_edit_mode="full_source",
        )
        candidate = "import torch\nclass ModelNew:\n    def forward(self, x): return x + 1\n"
        node = SearchNode("root", None, 0, source, "root")
        snapshot = NodeSnapshot("root", None, 0, None, "correct", None, None, 0, "root", 0, None, None)
        context = AgentContext("code", snapshot, snapshot)
        proposal = PlanProposal("rewrite", "rewrite full module", [], "compiles")
        expected = object()

        class Agent:
            def run(self, *args):
                return candidate

        evaluator = Mock()
        evaluator.evaluate.return_value = expected
        code, evaluation = _evaluate_plan_code(
            task, Mock(), evaluator, Agent(), node, proposal, context, {}
        )
        self.assertEqual(code, candidate)
        self.assertIs(evaluation, expected)
        evaluator.evaluate.assert_called_once_with(task, candidate, evaluator.evaluate.call_args.args[2])

        evaluator.reset_mock()
        evaluator.evaluate.return_value = expected
        proposal_out, code, evaluation = _evaluate_debug(
            task, Mock(), evaluator, Agent(), node, context
        )
        self.assertEqual(code, candidate)
        self.assertEqual(proposal_out.anchor_edits, [])
        self.assertIs(evaluation, expected)
        evaluator.evaluate.assert_called_once()

    def test_full_source_prompts_and_payloads_omit_region_contract(self):
        source = (
            "# <<<IMPROVE:kernel>>>\npass\n# <<<END_IMPROVE>>>\n"
            "class ModelNew: pass\n"
        )
        task = TaskSpec(
            "test", "test", source, source, "ModelNew", "Model", [], [],
            benchmark_family="kb_musa", backend="musa", candidate_edit_mode="full_source",
        )
        for role in ("plan", "code", "debug", "search"):
            prompt = _task_prompt_suffix(task, role).lower()
            self.assertIn("no frozen regions", prompt)
            self.assertNotIn("edit only the improve anchor bodies", prompt)
        self.assertEqual(_task_metadata(task)["grounded_regions"], [])



    def test_full_source_four_roles_receive_errors_without_anchor_metadata(self):
        source = "class ModelNew: pass\n"
        task = TaskSpec(
            "test", "test", source, source, "ModelNew", "Model", [], [],
            benchmark_family="kb_musa", backend="musa", candidate_edit_mode="full_source",
        )
        message = "kb_musa_official_failure_message: unknown function symbol"
        node = SearchNode("root", None, 0, source, "root", logs=[message])
        snapshot = NodeSnapshot(
            "root", None, 0, None, "compile_fail", None, None, 0, "root", 0, None, "compile",
            anchor_edits=[{"anchor_name": "old", "instruction": "old"}],
            changed_anchor_excerpts={"old": "old source"},
        )
        context = AgentContext("code", snapshot, snapshot)
        proposal = PlanProposal("rewrite", "rewrite", [], "correct")
        provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
        provider._chat = Mock(return_value=source)
        provider._chat_json_object = Mock(return_value={
            "strategy_name": "rewrite", "strategy_summary": "rewrite",
            "expected_gain": "correct", "code": source,
        })
        for operation, method in (
            (lambda: provider.propose_plan(task, node, context), "_chat_json_object"),
            (lambda: provider.generate_code(task, node, proposal, context), "_chat"),
            (lambda: provider.debug_code(task, node, context), "_chat"),
            (lambda: provider.generate_search_candidate(task, node, context), "_chat_json_object"),
        ):
            operation()
            call = getattr(provider, method).call_args.kwargs
            self.assertEqual(call["user_payload"]["failure_logs"], [message])
            self.assertNotIn("available_anchors", call["user_payload"])
            self.assertNotIn("grounded_regions", call["user_payload"]["task_metadata"])
            self.assertNotIn("anchor_edits", call["user_payload"]["current_node"])
            self.assertNotIn("changed_anchor_excerpts", call["user_payload"]["current_node"])
            for forbidden in ("smallest local fix", "edit only", "Do not delete, rename", "keep the scaffold"):
                self.assertNotIn(forbidden, call["system_prompt"])

    def test_default_and_other_backends_keep_anchor_gate(self):
        source = "class ModelNew: pass\n"
        task = TaskSpec(
            "test", "test", source, source, "ModelNew", "Model", [], [],
            benchmark_family="kb_musa", backend="musa",
        )
        self.assertFalse(task.allows_full_source)
        node = SearchNode("root", None, 0, source, "root")
        proposal = PlanProposal("rewrite", "rewrite", [], "correct")
        evaluator, agent = Mock(), Mock()
        stats = {"invalid_proposals": 0}
        _, evaluation = _evaluate_plan_code(task, Mock(), evaluator, agent, node, proposal, Mock(), stats)
        self.assertEqual(evaluation.failure_type, "invalid_anchor_edit")
        self.assertEqual(stats["invalid_proposals"], 1)
        evaluator.evaluate.assert_not_called()
        agent.run.assert_not_called()
        task.benchmark_family = "kernelbench"
        task.backend = "cuda"
        task.candidate_edit_mode = "full_source"
        self.assertFalse(task.allows_full_source)


if __name__ == "__main__":
    unittest.main()
