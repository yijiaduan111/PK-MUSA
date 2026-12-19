"""CPU contracts for MCU sampling and its existing LLM feedback channel."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.profile_feedback import profile_live_candidate
from src.evaluation.musa_profile import METRICS, parse_mcu_output, profile_candidate
from src.models import AgentContext, NodeSnapshot, SearchNode, TaskSpec
from src.providers.openai_provider import OpenAICompatibleConfig, OpenAICompatibleProvider


def capture(*, value="1.5", replay_indices=(1,)):
    lines = ['==PROF== Profiling "1:0:init" - 0 (1/1): Application replay pass 0',
             "KW_MCU_FORWARD_BEGIN",
             '==PROF== Profiling "1:0:compute" - 1 (1/1): Application replay pass 0',
             "KW_MCU_FORWARD_END"]
    if replay_indices != (1,):
        lines += ["KW_MCU_FORWARD_BEGIN"]
        lines += [f'==PROF== Profiling "1:0:compute" - {i} (1/1): Application replay pass 1' for i in replay_indices]
        lines += ["KW_MCU_FORWARD_END"]
    for name in ("init", "compute"):
        lines += [f"  12 - {name}(float*) (1, 1, 1)x(256, 1, 1), Context 1, Stream 0, Device 0"]
        lines += [f"    {metric} ns {value}" for metric in METRICS]
    return "\n".join(lines)


def test_only_marked_forward_has_usable_finite_counters():
    rows = parse_mcu_output(capture())
    assert len(rows) == 1
    assert rows[0]["kernel"].startswith("compute")
    assert rows[0]["profile_index"] == 1
    assert rows[0]["metrics"][METRICS[0]] == 1.5


@pytest.mark.parametrize("text", [
    capture()+"\n==ERROR== Metric does not exist",
    capture()+"\n==PROF== process exit, exit code(1)",
    capture(value="nan"), capture(value="inf"), capture(value="-2"),
    capture().replace("KW_MCU_FORWARD_BEGIN", "not a marker"),
    capture().replace("mp__cycles_active.max", "missing_counter"),
    capture(replay_indices=(0,)),
    capture().replace(' - 1 (1/1)', ' - 4 (1/1)'),
])
def test_invalid_or_ambiguous_mcu_results_are_rejected(text):
    with pytest.raises(ValueError):
        parse_mcu_output(text)


def test_invalid_optional_counter_is_excluded_but_core_counters_survive():
    text = capture().replace("l1__sector_hit_rate.pct ns 1.5", "l1__sector_hit_rate.pct ns -99")
    row = parse_mcu_output(text)[0]
    assert row["metrics"][METRICS[0]] == 1.5
    assert METRICS[5] not in row["metrics"]


def test_unvalidated_candidates_never_start_mcu():
    stats = {}
    node = SimpleNamespace(correct=False, compile_ok=True)
    assert profile_candidate(None, [], node, None, stats) == {}
    assert stats["profile_feedback_status"] == "candidate_not_validated"


def test_artifact_must_match_exact_correct_candidate():
    stats = {}
    node = SimpleNamespace(correct=True, compile_ok=True, code="new code")
    assert profile_candidate(None, [], node, None, stats) == {}
    assert stats["profile_feedback_status"] == "missing_validated_artifact"


def test_optional_adapter_failure_does_not_abort_search():
    adapter = SimpleNamespace(profile_candidate=Mock(side_effect=RuntimeError("tool unavailable")))
    stats = {}
    assert profile_live_candidate(SimpleNamespace(backend="musa"), None, None, stats, adapter) == {}
    assert stats["profile_feedback_status"] == "RuntimeError"


def test_musa_feedback_arrives_in_full_source_plan_without_edit_restrictions():
    code = "class ModelNew: pass\n"
    task = TaskSpec("test", "test", code, code, "forward", "forward", [], [],
                    benchmark_family="kb_musa", backend="musa", candidate_edit_mode="full_source")
    node = SearchNode("root", None, 0, code, "root")
    snapshot = NodeSnapshot("root", None, 0, None, "correct", None, None, 0, "root", 0, None, None)
    context = AgentContext("plan", snapshot, snapshot)
    context.performance_feedback = {"backend": "musa", "observed_code_hash": "abc",
                                    "top_launches": [{"compute_pct_of_peak": 45.2}]}
    provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
    provider._chat_json_object = Mock(return_value={"strategy_name": "test", "strategy_summary": "test", "expected_gain": "test"})
    provider.propose_plan(task, node, context)
    payload = provider._chat_json_object.call_args.kwargs["user_payload"]
    assert payload["hardware_feedback"] == context.performance_feedback
    assert "available_anchors" not in payload


def test_phase_two_profiles_reevaluated_root_before_first_plan():
    import src.core.workflow as workflow
    from src.models import EvaluationResult, PlanProposal, StarkConfig
    from unittest.mock import patch

    code = "class ModelNew: pass\n"
    task = TaskSpec("test", "test", code, code, "forward", "forward", [], [],
                    benchmark_family="kb_musa", backend="musa", candidate_edit_mode="full_source")
    evaluation = EvaluationResult(True, True, 1.0, 1.0, speedup=1.0)
    events = []
    feedback = {"observed_code_hash": "root-hash"}

    def profile(task, config, node, stats):
        events.append("profile")
        assert node.node_id == "root" and node.correct
        return feedback

    def plan(task, node, context):
        events.append("plan")
        assert context.performance_feedback == feedback
        return PlanProposal("test", "test", [], "test")

    evaluator = SimpleNamespace(evaluate=Mock(return_value=evaluation), profile_candidate=Mock(side_effect=profile))
    with patch.object(workflow.PlanAgent, "run", side_effect=plan), \
         patch.object(workflow, "_evaluate_plan_code", return_value=(code + "# changed\n", evaluation)):
        result = workflow.run_stark(task, StarkConfig(max_attempts=1, profile_feedback_enabled=True), None, evaluator)
    assert events == ["profile", "plan"]
    assert result.stats["attempt_count"] == 1


def test_failed_root_profile_can_retry_after_a_validated_child():
    import src.core.workflow as workflow
    from src.models import EvaluationResult, PlanProposal, StarkConfig
    from unittest.mock import patch

    code = "class ModelNew: pass\n"
    task = TaskSpec("test", "test", code, code, "forward", "forward", [], [],
                    benchmark_family="kb_musa", backend="musa", candidate_edit_mode="full_source")
    evaluation = EvaluationResult(True, True, 1.0, 1.0, speedup=1.0)
    feedback = {"observed_code_hash": "child-hash"}
    plans = []

    def plan(task, node, context):
        plans.append(context.performance_feedback)
        return PlanProposal("test", "test", [], "test")

    adapter = Mock(side_effect=[{}, feedback])
    evaluator = SimpleNamespace(evaluate=Mock(return_value=evaluation), profile_candidate=adapter)
    with patch.object(workflow.PlanAgent, "run", side_effect=plan), \
         patch.object(workflow, "_evaluate_plan_code", return_value=(code + "# changed\n", evaluation)):
        workflow.run_stark(task, StarkConfig(max_attempts=2, profile_feedback_enabled=True), None, evaluator)
    assert adapter.call_count == 2
    assert plans == [{}, feedback]
