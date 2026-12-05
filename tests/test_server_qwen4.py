#!/usr/bin/env python3
"""Verify Qwen4's streaming OpenAI tool turn and the following tool result."""

import json
import os
from pathlib import Path
import subprocess
import time

from test_server import free_port, http_req, sse_req


def main():
    root = Path(__file__).resolve().parent.parent
    model = os.environ.get(
        "QW3_QWEN4_MODEL",
        str(root / "../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"),
    )
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    endpoint = f"{base}/v1/chat/completions"
    with subprocess.Popen(
        [str(root / "start-qwen4-server.sh"), "-m", model, "--port", str(port)],
        cwd=root,
    ) as server:
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with {server.returncode}")
                try:
                    if http_req(f"{base}/health", timeout=1)[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("server did not become healthy")

            request = {
                "messages": [
                    {"role": "user", "content": "Call read_file for notes.txt now. Use the tool result to report the code."},
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read the contents of a file at a path.",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                            "additionalProperties": False,
                        },
                    },
                }],
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_completion_tokens": 256,
                "thinking": {"type": "enabled"},
                "reasoning_effort": "low",
            }
            chunks, done = sse_req(endpoint, request)
            choices = [choice for chunk in chunks for choice in chunk["choices"]]
            assert done and choices[-1]["finish_reason"] == "tool_calls", choices[-1]
            calls = [call for choice in choices for call in choice["delta"].get("tool_calls", [])]
            assert len(calls) == 1 and calls[0]["index"] == 0, calls
            call = {key: value for key, value in calls[0].items() if key != "index"}
            assert call["id"] and call["type"] == "function", call
            assert call["function"]["name"] == "read_file", call
            assert json.loads(call["function"]["arguments"]) == {"path": "notes.txt"}, call
            reasoning = "".join(choice["delta"].get("reasoning_content", "") for choice in choices)
            content = "".join(choice["delta"].get("content", "") for choice in choices)
            assert "<tool_call>" not in content and "<tool_call>" not in reasoning
            request["messages"] += [
                {"role": "assistant", "content": content or None,
                 "reasoning_content": reasoning, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "The code is AZURE-762."},
            ]
            chunks, done = sse_req(endpoint, request)
            choices = [choice for chunk in chunks for choice in chunk["choices"]]
            assert done and choices[-1]["finish_reason"] == "stop", choices[-1]
            answer = "".join(choice["delta"].get("content", "") for choice in choices)
            assert "AZURE-762" in answer, answer

            request["messages"] = request["messages"][:1]
            request.pop("reasoning_effort")
            request["thinking"] = {"type": "disabled"}
            request["stream"] = False
            status, _, body = http_req(endpoint, "POST", request)
            assert status == 200, body
            choice = json.loads(body)["choices"][0]
            assert choice["finish_reason"] == "tool_calls", choice
            assert "reasoning_content" not in choice["message"], choice
            print("PASS Qwen4: streamed tool call, tool-result continuation, and non-thinking JSON.")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
