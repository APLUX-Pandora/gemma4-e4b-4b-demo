"""Example 07: Native Tool Calling (2-turn KV cache loop) and Structured Output (json_schema)."""

from __future__ import annotations

import json
from pathlib import Path

from pandora_gemma4_e4b import DynamicCache, LanguageModel

MODEL_DIR = Path("models")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. Tokyo"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]


def run_local_tool(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json or "{}")
    if name == "get_weather":
        city = args.get("city", "Unknown")
        unit = args.get("unit", "celsius")
        return json.dumps({"city": city, "temperature": 22, "unit": unit, "condition": "sunny"})
    return json.dumps({"error": f"unknown tool: {name}"})


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        print("Capabilities:", {
            k: model.capabilities.get(k)
            for k in ("tools", "parallel_tool_calls", "tool_format", "response_format")
        })

        # 1. Two-turn tool-calling loop with DynamicCache KV reuse
        with DynamicCache() as cache:
            turn1 = model.generate(
                [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
                tools=TOOLS,
                tool_choice="auto",
                past_key_values=cache,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
            )
            print(f"\n[Turn 1] finish_reason={turn1.finish_reason} tool_calls={turn1.tool_calls}")
            if turn1.tool_calls:
                tool_msgs = []
                for tc in turn1.tool_calls:
                    out = run_local_tool(tc["name"], tc["arguments"])
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["name"],
                            "content": out,
                        }
                    )
                turn2 = model.generate(
                    tool_msgs,
                    tools=TOOLS,
                    past_key_values=cache,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    top_k=64,
                )
                print(
                    f"[Turn 2] cached_tokens={turn2.statistics.get('cached_tokens')} "
                    f"finish_reason={turn2.finish_reason}"
                )
                print(f"[Turn 2] answer: {turn2.text}")

        # 2. Grammar-constrained JSON Schema structured output
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"},
                "population_millions": {"type": "number"},
            },
            "required": ["city", "country", "population_millions"],
        }
        structured = model.generate(
            [{"role": "user", "content": "Return Tokyo's city, country, and approximate population in millions as JSON."}],
            response_format={"type": "json_schema", "json_schema": {"name": "city_info", "schema": schema}},
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        )
        print(f"\n[Structured Output] finish_reason={structured.finish_reason}")
        print(structured.text)
        parsed = json.loads(structured.text)
        assert isinstance(parsed["city"], str) and isinstance(parsed["country"], str)


if __name__ == "__main__":
    main()
