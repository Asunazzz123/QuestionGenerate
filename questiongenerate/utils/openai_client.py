"""Small client for OpenAI-compatible Chat Completions endpoints."""

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI

from .env import ModelProfile


class CompletionError(RuntimeError):
    """A sanitized error suitable for writing to evaluation results."""


class OpenAIChatClient:
    def __init__(self, profile: ModelProfile, *, timeout: float = 90, max_retries: int = 2):
        self.profile = profile
        self.client = OpenAI(
            base_url=profile.base_url,
            api_key=profile.api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    def complete(self, messages: list[dict[str, str]]) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.profile.model, messages=messages, stream=False,
            )
        except APIStatusError as exc:
            raise CompletionError(f"HTTP {exc.status_code}") from None
        except APITimeoutError:
            raise CompletionError("request timed out") from None
        except APIConnectionError:
            raise CompletionError("endpoint connection failed") from None
        except APIError:
            raise CompletionError("endpoint returned an invalid Chat Completions response") from None

        choices = getattr(response, "choices", None)
        if not isinstance(choices, list) or not choices:
            raise CompletionError("response did not include a completion choice")
        choice = choices[0]
        if getattr(choice, "finish_reason", None) not in (None, "stop"):
            raise CompletionError("completion ended without a final response")
        content = getattr(getattr(choice, "message", None), "content", None)
        if not isinstance(content, str) or not content.strip():
            raise CompletionError("completion did not include final text")
        return content

    def close(self):
        self.client.close()
