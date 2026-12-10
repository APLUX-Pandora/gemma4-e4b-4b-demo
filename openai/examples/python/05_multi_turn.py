"""Multi-turn conversation, previous_response_id chaining, and KV /context + /reset over HTTP.

Usage:
  python openai/examples/python/05_multi_turn.py                 # run full demo
  python openai/examples/python/05_multi_turn.py --keep          # keep conversation and print id
  python openai/examples/python/05_multi_turn.py <conv_id>       # resume saved conversation
  python openai/examples/python/05_multi_turn.py --delete <id>   # delete saved conversation
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")


def http_json(method: str, path: str) -> dict:
    headers = {}
    if API_KEY and API_KEY != "local":
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(f"{BASE_URL}{path}", headers=headers, method=method)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn conversation & KV reset over HTTP.")
    parser.add_argument("conversation_id", nargs="?", default=None)
    parser.add_argument("--keep", action="store_true", help="Keep the created conversation instead of deleting it.")
    parser.add_argument("--delete", action="store_true", help="Delete the given conversation_id.")
    args = parser.parse_args()

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    if args.delete:
        if not args.conversation_id:
            parser.error("--delete requires a conversation_id")
        client.conversations.delete(args.conversation_id)
        print("Deleted:", args.conversation_id)
        return

    if args.conversation_id:
        resp = client.responses.create(
            model="Gemma4-E4B-4B",
            conversation=args.conversation_id,
            input="Repeat the project code I told you earlier.",
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print("Resumed reply:", resp.output_text)
        print("cached_tokens:", resp.usage.input_tokens_details.cached_tokens)
        return

    # Part 1: Persistent conversation with KV cache reuse, /context inspection, and /reset
    conv = client.conversations.create()
    print("conversation_id:", conv.id)
    try:
        r1 = client.responses.create(
            model="Gemma4-E4B-4B",
            conversation=conv.id,
            input="Remember this project code: ORION-42. Reply OK.",
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print("Turn 1:", r1.output_text)

        r2 = client.responses.create(
            model="Gemma4-E4B-4B",
            conversation=conv.id,
            input="What project code did I ask you to remember?",
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print("Turn 2:", r2.output_text)
        print("Turn 2 cached_tokens:", r2.usage.input_tokens_details.cached_tokens)

        ctx_before = http_json("GET", f"/edge_extension/conversations/{conv.id}/context")
        print("Context before reset:", ctx_before)

        reset_res = http_json("POST", f"/edge_extension/conversations/{conv.id}/reset")
        print("Reset response:", reset_res)

        ctx_after = http_json("GET", f"/edge_extension/conversations/{conv.id}/context")
        print("Context after reset:", ctx_after)

        items = client.conversations.items.list(conv.id)
        print("Display items preserved:", len(items.data))

        r3 = client.responses.create(
            model="Gemma4-E4B-4B",
            conversation=conv.id,
            instructions="You are a concise assistant who always replies in one sentence.",
            input="After the context reset, remember this project code: ORION-42. Reply OK.",
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print("After reset reply:", r3.output_text)
        print("After reset cached_tokens:", r3.usage.input_tokens_details.cached_tokens)
    finally:
        if not args.keep:
            client.conversations.delete(conv.id)

    # Part 2: Stateless response chaining via previous_response_id
    p1 = client.responses.create(
        model="Gemma4-E4B-4B",
        input="My secret number is 739. Reply OK.",
        store=True,
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    p2 = client.responses.create(
        model="Gemma4-E4B-4B",
        previous_response_id=p1.id,
        input="What is my secret number?",
        store=True,
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    print("previous_response_id Turn 1:", p1.output_text)
    print("previous_response_id Turn 2:", p2.output_text)
    print("previous_response_id cached_tokens:", p2.usage.input_tokens_details.cached_tokens)


if __name__ == "__main__":
    main()
