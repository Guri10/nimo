"""Mocked tests for the LangGraph agent."""

from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from nimo.agent.graph import run_episode_graph
from nimo.environment import GridWorld
from nimo.memory.rolling import RollingMemory


def _tc(name: str, tid: str) -> dict:
    return {"name": name, "args": {}, "id": tid, "type": "tool_call"}


@patch("nimo.agent.graph.ChatAnthropic")
def test_graph_reaches_goal_one_agent_turn(mock_chat: MagicMock) -> None:
    world = GridWorld.from_layout(2, 2, set(), (0, 0), (0, 1))
    memory = RollingMemory(10)
    initial = ["Episode started. You do not know your position or the destination."]
    transcript: list[str] = []

    bound = MagicMock()
    mock_chat.return_value.bind_tools.return_value = bound
    bound.invoke.side_effect = [
        AIMessage(content="", tool_calls=[_tc("move_east", "1")]),
    ]

    success, steps = run_episode_graph(
        world=world,
        memory=memory,
        initial_observation_lines=initial,
        transcript=transcript,
        model="claude-test",
        max_tokens=256,
        max_api_turns=5,
    )

    assert success is True
    assert steps == 1
    assert bound.invoke.call_count == 1
    assert any("destination_reached" in line for line in transcript)


@patch("nimo.agent.graph.ChatAnthropic")
def test_graph_stops_when_no_tool_calls(mock_chat: MagicMock) -> None:
    world = GridWorld.from_layout(2, 2, set(), (0, 0), (1, 1))
    memory = RollingMemory(10)
    initial = ["Episode started. You do not know your position or the destination."]
    transcript = []

    bound = MagicMock()
    mock_chat.return_value.bind_tools.return_value = bound
    bound.invoke.return_value = AIMessage(content="I stop.")

    success, steps = run_episode_graph(
        world=world,
        memory=memory,
        initial_observation_lines=initial,
        transcript=transcript,
        model="claude-test",
        max_tokens=256,
        max_api_turns=5,
    )

    assert success is False
    assert steps == 0
    assert bound.invoke.call_count == 1
    assert any("no tool calls" in line for line in transcript)


@patch("nimo.agent.graph.ChatAnthropic")
def test_graph_two_tool_turns_reach_goal(mock_chat: MagicMock) -> None:
    """Two LLM turns with one move each; episode ends at goal before a third LLM call."""
    world = GridWorld.from_layout(1, 3, set(), (0, 0), (0, 2))
    memory = RollingMemory(10)
    initial = ["Episode started. You do not know your position or the destination."]
    transcript = []

    bound = MagicMock()
    mock_chat.return_value.bind_tools.return_value = bound
    bound.invoke.side_effect = [
        AIMessage(content="", tool_calls=[_tc("move_east", "a")]),
        AIMessage(content="", tool_calls=[_tc("move_east", "b")]),
    ]

    success, steps = run_episode_graph(
        world=world,
        memory=memory,
        initial_observation_lines=initial,
        transcript=transcript,
        model="claude-test",
        max_tokens=256,
        max_api_turns=8,
    )

    assert success is True
    assert steps == 2
    assert bound.invoke.call_count == 2
