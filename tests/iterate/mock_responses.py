"""Scripted responses used by the stock CLI window test."""

import json


def mock_stream(i, force, script):
    item = None
    if i < len(script):
        name, args = script[i]
        item = dict(
            type="function_call",
            id=f"fc_{i}",
            call_id=f"call_{i}",
            namespace="mcp__xsteer",
            name=name,
            arguments=json.dumps(args),
        )
    n = 9000 if force else 42
    response = dict(
        id=f"response_{i}",
        object="response",
        model="gpt-6.2-sol",
        status="completed",
        output=[item] if item else [],
        usage=dict(input_tokens=n, output_tokens=5, total_tokens=n + 5),
    )
    events = [
        dict(type="response.created", response=dict(response, status="in_progress", output=[]))
    ]
    if item:
        for kind in ("added", "done"):
            events.append(dict(type=f"response.output_item.{kind}", output_index=0, item=item))
    events.append(dict(type="response.completed", response=response))
    return "".join("data: " + json.dumps(e) + "\n\n" for e in events).encode()
