"""OpenAI API Example 07: Native Tool Calling and Structured Output (json_schema)."""

from __future__ import annotations

import json
import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
MODEL = os.environ.get("OPENAI_MODEL", "Gemma4-E4B-4B")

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
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    # 1. Two-turn tool calling
    messages = [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}]
    resp1 = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    msg1 = resp1.choices[0].message
    print(f"[Turn 1] finish_reason={resp1.choices[0].finish_reason} tool_calls={msg1.tool_calls}")
    if msg1.tool_calls:
        messages.append(msg1.model_dump())
        for tc in msg1.tool_calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.function.name,
                    "content": run_local_tool(tc.function.name, tc.function.arguments),
                }
            )
        resp2 = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print(f"[Turn 2] finish_reason={resp2.choices[0].finish_reason}")
        print(f"[Turn 2] answer: {resp2.choices[0].message.content}")

    # 2. Structured output (json_schema)
    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "population_millions": {"type": "number"},
        },
        "required": ["city", "country", "population_millions"],
    }
    resp3 = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Return Tokyo's city, country, and approximate population in millions as JSON."}],
        response_format={"type": "json_schema", "json_schema": {"name": "city_info", "schema": schema}},
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    print(f"\n[Structured Output] finish_reason={resp3.choices[0].finish_reason}")
    print(resp3.choices[0].message.content)
    json.loads(resp3.choices[0].message.content)


if __name__ == "__main__":
    main()
