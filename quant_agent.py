"""Gemini-driven quant researcher. Same manual tool loop as agent.py, with Verity's tools and no GPU sandbox."""
from __future__ import annotations

import json
import os
from typing import Any, Optional

from logger import log_step, print_panel, print_status
from verity import Engine, autopilot
from verity.data import synthetic_market
from verity.tools import SYSTEM_PROMPT, build_tools

MODEL = os.environ.get("QUANT_AGENT_MODEL", "gemini-3-pro-preview")


def run_quant_loop(task: str, dataset: Optional[str] = None, max_steps: int = 25, test_mode: bool = False,
                   engine: Optional[Engine] = None, client: Any = None) -> str:
    """Investigate ``task`` on ``dataset`` and return the final report text."""
    engine = engine or Engine()
    if dataset is None:
        dataset = engine.add_dataset(synthetic_market(edge=0.1))["id"]
        print_status("No dataset given: using a simulated market. Import real prices with "
                     "`python -m verity import`.", "warning")
    engine.panel(dataset)
    print_panel(f"{task}\n\nDataset: {dataset}", "Quant Research", "bold green")

    if test_mode:
        rep = autopilot(engine, dataset, budget=20)["report"]
        text = "\n".join([f"Signal: {rep['signal']}", *(f"{g['status']:>7}  {g['title']}: {g['summary']}"
                                                       for g in rep["gates"]), f"Verdict: {rep['verdict']['label']}"])
        print_panel(text, "Final Report (test mode, no LLM)", "bold green")
        return text

    from google import genai
    from google.genai import types

    client = client or genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    tools = build_tools(engine, source="gemini")
    config = types.GenerateContentConfig(
        tools=list(tools.values()), system_instruction=SYSTEM_PROMPT,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH, include_thoughts=True))
    history = [types.Content(role="user", parts=[types.Part.from_text(text=f"Research task: {task}\nDataset: {dataset}")])]

    text = ""
    for step in range(1, max_steps + 1):
        print_status(f"Step {step}...", "dim")
        if step == max_steps:
            history.append(types.Content(role="user", parts=[types.Part.from_text(
                text="This is the last step. Do not call tools. Write your final report now.")]))
        response = client.models.generate_content(model=MODEL, contents=history, config=config)
        content = response.candidates[0].content if response.candidates else None
        if content is None or not content.parts:
            print_status("The model returned an empty response.", "error")
            break
        history.append(content)  # keeps thought signatures intact
        calls = [p.function_call for p in content.parts if p.function_call]
        thoughts = "\n".join(p.text for p in content.parts if p.text and getattr(p, "thought", False))
        text = "\n".join(p.text for p in content.parts if p.text and not getattr(p, "thought", False)) or text
        if thoughts:
            print_panel(thoughts, "Agent Thinking", "thought")
        if not calls:
            break
        replies = []
        for call in calls:
            args = dict(call.args or {})
            print_panel(f"{call.name}({json.dumps(args)})", "Tool Call", "code")
            fn = tools.get(call.name)
            result = fn(**args) if fn else {"error": f"Unknown tool '{call.name}'."}
            log_step("QUANT_TOOL", f"{call.name}({args})")
            if "error" in result:
                print_status(result["error"], "warning")
            replies.append(types.Part.from_function_response(name=call.name, response=result))
        history.append(types.Content(role="tool", parts=replies))
    print_panel(text or "No report was produced.", "Final Report", "bold green")
    return text
