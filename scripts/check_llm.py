"""Check live function calling with a harmless local challenge."""

import json
from secrets import token_hex

from thndr_compliance.llm import (
    GatewayError,
    PromptMessage,
    Tool,
    ToolResult,
    model_client_from_env,
)

TOOL = Tool(
    name="read_probe_value",
    description="Read the local value for this connectivity check.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
)


def main() -> None:
    prompt = PromptMessage("user", "Read the probe value with the tool and repeat it exactly.")
    with model_client_from_env() as route:
        request = route.complete([prompt], tools=[TOOL], required_tool=TOOL.name)
        if len(request.tool_calls) != 1 or request.tool_calls[0].name != TOOL.name:
            raise GatewayError("The LLM did not return the requested tool call.")
        call = request.tool_calls[0]
        try:
            arguments = json.loads(call.arguments)
        except (TypeError, ValueError):
            raise GatewayError("The LLM returned invalid tool arguments.") from None
        if arguments != {}:
            raise GatewayError("The LLM returned unexpected tool arguments.")

        value = token_hex(8)
        final = route.complete(
            [prompt, request, ToolResult(call.id, json.dumps({"value": value}))],
            tools=[TOOL],
        )
        if final.tool_calls or value not in final.content:
            raise GatewayError("The final response did not use the tool result.")
    print("LLM function-call round trip passed.")


def cli() -> None:
    try:
        main()
    except GatewayError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    cli()
