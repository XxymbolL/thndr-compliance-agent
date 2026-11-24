"""Check live OmniRoute function calling with a harmless local challenge."""

import json
from secrets import token_hex

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from thndr_compliance.llm import GatewayError, OmniRoute

TOOL_NAME = "read_probe_value"
TOOL: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Read the local value for this connectivity check.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


def main() -> None:
    prompt: ChatCompletionMessageParam = {
        "role": "user",
        "content": "Read the probe value with the tool and repeat it exactly.",
    }
    with OmniRoute.from_env() as route:
        request = route.complete(
            [prompt],
            tools=[TOOL],
            tool_choice={"type": "function", "function": {"name": TOOL_NAME}},
        )
        calls = request.tool_calls or []
        if len(calls) != 1:
            raise GatewayError("OmniRoute did not return one tool call.")
        call = calls[0]
        if call.type != "function" or call.function.name != TOOL_NAME or not call.id:
            raise GatewayError("OmniRoute did not return the requested function call.")
        try:
            arguments = json.loads(call.function.arguments)
        except (TypeError, ValueError):
            raise GatewayError("OmniRoute returned invalid tool arguments.") from None
        if arguments != {}:
            raise GatewayError("OmniRoute returned unexpected tool arguments.")

        value = token_hex(8)
        final = route.complete(
            [
                prompt,
                request.model_dump(exclude_none=True),
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps({"value": value}),
                },
            ],
            tools=[TOOL],
        )
        if final.tool_calls or value not in (final.content or ""):
            raise GatewayError("The final response did not use the tool result.")
    print("OmniRoute function-call round trip passed.")


if __name__ == "__main__":
    try:
        main()
    except GatewayError as error:
        raise SystemExit(str(error)) from None
