import os
from collections.abc import Sequence
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

from dotenv import dotenv_values
from openai import (
    NOT_GIVEN,
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    DefaultHttpxClient,
    OpenAI,
)
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolParam,
)


class GatewayError(RuntimeError):
    """An OmniRoute failure safe to display to the user."""


class OmniRoute:
    def __init__(self, client: OpenAI, model: str):
        self._client = client
        self.model = model

    @classmethod
    def from_env(cls, env_file: Path = Path(".env")) -> Self:
        try:
            file_values = dotenv_values(env_file, interpolate=False)
        except (OSError, UnicodeError):
            raise GatewayError("Could not read the local OmniRoute configuration.") from None

        keys = ("BASE_URL", "API_KEY", "MODEL")
        values = {key: (os.environ.get(key, file_values.get(key)) or "").strip() for key in keys}
        missing = [key for key in keys if not values[key]]
        if missing:
            raise GatewayError(f"Missing OmniRoute configuration: {', '.join(missing)}.")

        base_url = values["BASE_URL"]
        try:
            parsed = urlsplit(base_url)
            valid_url = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.username is None
                and not parsed.query
                and not parsed.fragment
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            raise GatewayError("BASE_URL must be an HTTP or HTTPS API base URL.")

        client = OpenAI(
            base_url=base_url,
            api_key=values["API_KEY"],
            timeout=45.0,
            max_retries=0,
            http_client=DefaultHttpxClient(follow_redirects=False, trust_env=False),
        )
        return cls(client, values["MODEL"])

    def complete(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        tools: Sequence[ChatCompletionToolParam] = (),
        tool_choice: ChatCompletionToolChoiceOptionParam | None = None,
    ) -> ChatCompletionMessage:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools or NOT_GIVEN,
                tool_choice=tool_choice if tool_choice is not None else NOT_GIVEN,
            )
        except APIStatusError as error:
            raise GatewayError(f"OmniRoute returned HTTP {error.status_code}.") from None
        except APIConnectionError:
            raise GatewayError("Could not connect to OmniRoute or the request timed out.") from None
        except APIResponseValidationError:
            raise GatewayError("OmniRoute returned an invalid chat completion.") from None

        if (
            not isinstance(response, ChatCompletion)
            or not isinstance(response.choices, list)
            or not response.choices
        ):
            raise GatewayError("OmniRoute returned an invalid chat completion.")
        message = getattr(response.choices[0], "message", None)
        if not isinstance(message, ChatCompletionMessage):
            raise GatewayError("OmniRoute returned an invalid chat completion.")
        return message

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._client.close()
