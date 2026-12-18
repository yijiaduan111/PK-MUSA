"""Regression tests for backend-neutral feedback and candidate-aware prompts."""
from unittest import mock

from src.core.context import snapshot_node
from src.core.tree import TreeMemory
from src.models import AgentContext, NodeSnapshot, PlanProposal, SearchNode, StarkConfig, TaskSpec
from src.providers.openai_provider import OpenAICompatibleConfig, OpenAICompatibleProvider


PLACEHOLDER = '''MUSA_DEVICE_SRC = r"""
TORCH_CHECK(false, "KB-MUSA scaffold L2/P75: MUSA kernel is not implemented yet");
"""
'''
CORRECT = 'class ModelNew:\n    def forward(self, x): return x\n'


def task(source=PLACEHOLDER):
    return TaskSpec('test', 'test', source, source, 'forward', 'forward', [], [],
                    benchmark_family='kb_musa', backend='musa', candidate_edit_mode='full_source')


def run_roles(t, node):
    snap = NodeSnapshot(node.node_id, node.parent_id, node.depth, None,
                        'correct' if node.correct else 'compile_fail', None,
                        node.failure_type, 0, node.origin, 0, None, node.latest_failure_stage)
    ctx = AgentContext('plan', snap, snap)
    provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key='test'))
    provider._chat_json_object = mock.Mock(return_value={'strategy_name': 's', 'strategy_summary': 's',
                                                          'expected_gain': 'x', 'code': CORRECT})
    provider._chat = mock.Mock(return_value=CORRECT)
    proposal = PlanProposal('s', 's', [], 'x')
    outputs = []
    provider.propose_plan(t, node, ctx)
    outputs.append(provider._chat_json_object.call_args.kwargs['system_prompt'])
    provider.generate_search_candidate(t, node, ctx)
    outputs.append(provider._chat_json_object.call_args.kwargs['system_prompt'])
    provider.generate_code(t, node, proposal, ctx)
    outputs.append(provider._chat.call_args.kwargs['system_prompt'])
    provider.debug_code(t, node, ctx)
    outputs.append(provider._chat.call_args.kwargs['system_prompt'])
    return outputs


def test_initial_placeholder_is_identified_for_every_role():
    node = SearchNode('root', None, 0, PLACEHOLDER, 'root', correct=False)
    for prompt in run_roles(task(), node):
        assert 'current host wrapper is a fail-closed placeholder' in prompt
        assert 'MUSA_CPP_SRC' in prompt
        assert 'no frozen regions' in prompt


def test_later_nodes_and_validated_phase_two_root_are_not_called_placeholder():
    generated = SearchNode('n1', 'root', 1, CORRECT, 'plan_code', correct=True)
    rerooted = SearchNode('root', None, 0, CORRECT, 'root', correct=True)
    for t, node in [(task(), generated), (task(CORRECT), rerooted)]:
        for prompt in run_roles(t, node):
            assert 'current host wrapper is a fail-closed placeholder' not in prompt
            assert 'first plan must replace' not in prompt
            assert 'MUSA_CPP_SRC' in prompt
            assert 'no frozen regions' in prompt


def test_compile_failure_snapshot_does_not_inject_cuda():
    node = SearchNode('root', None, 0, PLACEHOLDER, 'root',
                      latest_failure_stage='compile', failure_type='musa_extension_build_error')
    snap = snapshot_node(TreeMemory(node, StarkConfig()), 'root')
    assert 'C++ and device-kernel signatures' in snap.memory_lesson
    assert 'CUDA' not in snap.memory_lesson



def test_experience_is_advisory_in_plan_code_and_debug_payloads():
    t = task()
    node = SearchNode('root', None, 0, PLACEHOLDER, 'root', correct=False)
    snap = NodeSnapshot(node.node_id, node.parent_id, node.depth, None,
                        'compile_fail', None, node.failure_type, 0, node.origin, 0, None, node.latest_failure_stage)
    ctx = AgentContext('plan', snap, snap)
    ctx.long_term = [{'task_name': 'earlier task', 'outcome': 'failed', 'lesson': 'specific failure'}]
    provider = OpenAICompatibleProvider(OpenAICompatibleConfig(api_key='test'))
    provider._chat_json_object = mock.Mock(return_value={'strategy_name': 's', 'strategy_summary': 's', 'expected_gain': 'x'})
    provider._chat = mock.Mock(return_value=CORRECT)
    proposal = PlanProposal('s', 's', [], 'x')
    provider.propose_plan(t, node, ctx)
    calls = [provider._chat_json_object.call_args.kwargs]
    provider.generate_code(t, node, proposal, ctx)
    calls.append(provider._chat.call_args.kwargs)
    provider.debug_code(t, node, ctx)
    calls.append(provider._chat.call_args.kwargs)
    for call in calls:
        assert call['user_payload']['task_experience_memory'][0]['lesson'] == 'specific failure'
        assert 'unverified historical advice, not a constraint' in call['system_prompt']
        assert 'all source remains editable' in call['system_prompt']
