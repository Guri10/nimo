"""LangGraph state machine: LLM (LangChain ChatAnthropic) + grid tool execution."""

from __future__ import annotations

import sys
from typing import Annotated, Any, Literal, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from nimo.agent.prompts import SYSTEM_PROMPT
from nimo.environment.grid_world import GridWorld, StepResult
from nimo.memory.rolling import RollingMemory
from nimo.tools.executor import apply_tool
from nimo.tools.schemas import TOOL_DEFINITIONS


class NimoState(TypedDict):
    """Graph state: LangChain messages plus episode counters."""

    messages: Annotated[list[BaseMessage], add_messages]
    api_turn: int
    env_steps: int
    episode_done: bool
    success: bool


def _system_with_memory(memory: RollingMemory) -> str:
    return f"{SYSTEM_PROMPT}\n\n{memory.format_for_prompt()}"


def _print_stream_text_chunk(chunk: AIMessageChunk) -> None:
    """Write incremental assistant text from one stream chunk to stdout."""
    c = chunk.content
    if isinstance(c, str) and c:
        sys.stdout.write(c)
        sys.stdout.flush()
    elif isinstance(c, list):
        for block in c:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text") or ""
                if isinstance(t, str) and t:
                    sys.stdout.write(t)
                    sys.stdout.flush()


def _assistant_visible_text(msg: AIMessage) -> str | None:
    c = msg.content
    if isinstance(c, str) and c.strip():
        return c.strip()
    if isinstance(c, list):
        parts: list[str] = []
        for block in c:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text", "")
                if isinstance(t, str) and t.strip():
                    parts.append(t.strip())
        if parts:
            return "\n".join(parts)
    return None


def _make_grid_tools(
    world: GridWorld,
    memory: RollingMemory,
    transcript: list[str],
    *,
    echo_stdout: bool = False,
) -> list[StructuredTool]:
    tools: list[StructuredTool] = []

    for spec in TOOL_DEFINITIONS:
        name = spec["name"]
        desc = spec["description"]

        def _run(_tool_name: str = name) -> str:
            line_tool = f"[tool] {_tool_name}"
            transcript.append(line_tool)
            if echo_stdout:
                print(line_tool, flush=True)
            try:
                result = apply_tool(world, _tool_name)
            except ValueError as exc:
                result = StepResult(
                    observations=[f"tool_error: {exc}"],
                    done=False,
                    moved_successfully=False,
                )
            obs_lines = list(result.observations)
            line_env = "[env] " + " | ".join(obs_lines)
            transcript.append(line_env)
            if echo_stdout:
                print(line_env, flush=True)
            memory.append_turn(_tool_name, obs_lines, assistant_preamble=None)
            return "\n".join(obs_lines)

        tools.append(StructuredTool.from_function(_run, name=name, description=desc))

    return tools


def build_episode_graph(
    *,
    world: GridWorld,
    memory: RollingMemory,
    transcript: list[str],
    model: str,
    max_tokens: int,
    max_api_turns: int,
    stream_stdout: bool = False,
) -> Any:
    """
    Compile a graph: `agent` -> (`tools` | END) -> (`agent` | END).

    Rolling memory is injected via `SystemMessage` on every `agent` node so user
    messages stay compatible with provider tool-result rules (no extra text in
    tool follow-ups when using raw Anthropic; LangChain handles pairing here).
    """
    tools = _make_grid_tools(world, memory, transcript, echo_stdout=stream_stdout)
    llm = ChatAnthropic(
        model=model,
        max_tokens=max_tokens,
        temperature=0,
    ).bind_tools(tools, tool_choice="any")

    def agent_node(state: NimoState) -> dict[str, Any]:
        if state["episode_done"]:
            return {}
        if state["api_turn"] >= max_api_turns:
            transcript.append("[stop] max api turns")
            return {"episode_done": True}

        sys_msg = SystemMessage(content=_system_with_memory(memory))
        msgs = [sys_msg, *state["messages"]]

        if stream_stdout:
            sys.stdout.write("\n[assistant] ")
            sys.stdout.flush()
            acc: AIMessageChunk | None = None
            for chunk in llm.stream(msgs):
                if not isinstance(chunk, AIMessageChunk):
                    continue
                if acc is None:
                    acc = chunk
                else:
                    acc = acc + chunk
                _print_stream_text_chunk(chunk)
            sys.stdout.write("\n")
            sys.stdout.flush()
            response = acc
        else:
            response = llm.invoke(msgs)

        if response is None or not isinstance(response, AIMessage):
            transcript.append("[stop] unexpected model response type")
            return {"episode_done": True, "api_turn": state["api_turn"] + 1}

        visible = _assistant_visible_text(response)
        if visible:
            transcript.append(f"[assistant text] {visible}")

        return {
            "messages": [response],
            "api_turn": state["api_turn"] + 1,
        }

    def tools_node(state: NimoState) -> dict[str, Any]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return {}

        calls = last.tool_calls or []
        if not calls:
            return {}

        tool_by_name = {t.name: t for t in tools}
        outs: list[ToolMessage] = []
        success = state["success"]
        episode_done = state["episode_done"]
        env_steps = state["env_steps"]

        for tc in calls:
            name = tc["name"]
            tid = tc["id"]
            args = tc.get("args") or {}
            fn = tool_by_name.get(name)
            if fn is None:
                text = f"tool_error: unknown tool {name!r}"
                transcript.append(f"[tool] {name} (missing)")
                transcript.append(f"[env] {text}")
            else:
                try:
                    text = fn.invoke(args)
                except Exception as exc:  # noqa: BLE001 — surface to model
                    text = f"tool_error: {exc}"
                    transcript.append(f"[env] {text}")

            if isinstance(text, str):
                if "destination_reached" in text:
                    success = True
                    episode_done = True
                elif "episode_ended: max_steps" in text or "episode_ended: already_done" in text:
                    episode_done = True

            env_steps += 1
            outs.append(ToolMessage(content=text, tool_call_id=tid))

        return {
            "messages": outs,
            "env_steps": env_steps,
            "episode_done": episode_done,
            "success": success,
        }

    def route_after_agent(state: NimoState) -> Literal["tools", "__end__"]:
        if state["episode_done"]:
            return "__end__"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        transcript.append("[stop] model returned no tool calls")
        return "__end__"

    def route_after_tools(state: NimoState) -> Literal["agent", "__end__"]:
        if state["episode_done"]:
            return "__end__"
        if state["api_turn"] >= max_api_turns:
            return "__end__"
        return "agent"

    g = StateGraph(NimoState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "__end__": END},
    )
    g.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "__end__": END},
    )

    return g.compile()


def run_episode_graph(
    *,
    world: GridWorld,
    memory: RollingMemory,
    initial_observation_lines: list[str],
    transcript: list[str],
    model: str,
    max_tokens: int,
    max_api_turns: int,
    stream_stdout: bool = False,
) -> tuple[bool, int]:
    first_text = (
        "### Situation\n"
        + "\n".join(initial_observation_lines)
        + "\n\nUse move_* tools (one or more per turn). Be terse."
    )

    graph = build_episode_graph(
        world=world,
        memory=memory,
        transcript=transcript,
        model=model,
        max_tokens=max_tokens,
        max_api_turns=max_api_turns,
        stream_stdout=stream_stdout,
    )

    if stream_stdout and transcript:
        print(transcript[0], flush=True)

    final = graph.invoke(
        {
            "messages": [HumanMessage(content=first_text)],
            "api_turn": 0,
            "env_steps": 0,
            "episode_done": False,
            "success": False,
        }
    )
    return bool(final.get("success")), int(final.get("env_steps", 0))
