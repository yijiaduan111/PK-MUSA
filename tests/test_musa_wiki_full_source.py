"""Wiki evidence must not undo the full-source editing policy."""
from unittest.mock import Mock

from src.models import AgentContext, NodeSnapshot, SearchNode, TaskSpec
from src.providers.openai_provider import OpenAICompatibleConfig, OpenAICompatibleProvider


def test_wiki_plan_preserves_full_source_and_supplies_actual_evidence():
    code = "class ModelNew: pass\n"
    task = TaskSpec("test", "test", code, code, "forward", "forward", [], [],
                    benchmark_family="kb_musa", backend="musa", candidate_edit_mode="full_source")
    node = SearchNode("root", None, 0, code, "root")
    snapshot = NodeSnapshot("root", None, 0, None, "compile_fail", None, None,
                            0, "root", 0, None, "compile")
    context = AgentContext("plan", snapshot, snapshot)
    context.operator_memory = [{"id": "musa-device-guard", "content": "Use c10::musa::kMUSA."}]
    provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key="test"))
    provider._chat_json_object = Mock(return_value={
        "strategy_name": "test", "strategy_summary": "test", "expected_gain": "test"})
    provider.propose_plan(task, node, context)
    call = provider._chat_json_object.call_args.kwargs
    assert call["user_payload"]["long_term_operator_memory"] == context.operator_memory
    assert "all candidate source remains editable" in call["system_prompt"]
    assert "grounded scaffold unchanged" not in call["system_prompt"]
    assert "Apply at most one" not in call["system_prompt"]
    assert "available_anchors" not in call["user_payload"]
