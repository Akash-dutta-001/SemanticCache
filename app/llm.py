
import json
import os
from pathlib import Path
from dotenv import load_dotenv
import urllib.error
import urllib.request

load_dotenv(
    dotenv_path=Path(__file__).resolve().parent.parent / '.env'
)


class LLMConfigurationError(Exception):
    """Raised when LLM configuration is missing or invalid."""


class LLMProviderError(Exception):
    """Raised when the LLM provider fails."""


def generate_answer(question: str) -> str:
    """
    Generate a genuine answer using an OpenAI-compatible API.
    """

    api_key = os.getenv("LLM_API_KEY", "").strip()

    base_url = os.getenv(
        "LLM_BASE_URL",
        "https://" + "api.openai.com" + "/v1"
    ).strip().rstrip("/")

    model = os.getenv(
        "LLM_MODEL",
        "gpt-4o-mini"
    ).strip()

    timeout = float(
        os.getenv("LLM_TIMEOUT_SECONDS", "45")
    )

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if not base_url or not model:
        raise LLMConfigurationError(
            "LLM_BASE_URL and LLM_MODEL must be configured"
        )

    if timeout <= 0:
        raise LLMConfigurationError(
            "LLM_TIMEOUT_SECONDS must be greater than zero"
        )

    # Require an API key for the official OpenAI endpoint.
    if "api.openai.com" in base_url.lower() and not api_key:
        raise LLMConfigurationError(
            "LLM_API_KEY is required for OpenAI"
        )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful and accurate AI assistant. "
                    "Answer questions clearly and directly. "
                    "Do not invent facts. "
                    "If uncertain, explain the uncertainty."
                )
            },
            {
                "role": "user",
                "content": question.strip()
            }
        ],
        "temperature": 0.2
    }

    headers = {
        "Content-Type": "application/json"
    }

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        url=f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST"
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        choices = result.get("choices", [])

        if not choices:
            raise LLMProviderError(
                "LLM provider returned no choices"
            )

        content = choices[0].get(
            "message", {}
        ).get("content")

        # Some compatible providers return content blocks.
        if isinstance(content, list):
            content = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
            )

        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError(
                "LLM provider returned an empty answer"
            )

        return content.strip()

    except urllib.error.HTTPError as error:
        try:
            error_body = error.read().decode(
                "utf-8",
                errors="replace"
            )

            try:
                parsed_error = json.loads(error_body)
                provider_error = parsed_error.get("error", {})

                if isinstance(provider_error, dict):
                    message = (
                        provider_error.get("message")
                        or provider_error.get("status")
                        or "No additional details"
                    )
                else:
                    message = str(provider_error)

            except json.JSONDecodeError:
                message = error_body.strip()

            message = " ".join(str(message).split())[:300]

            if not message:
                message = "No additional error details"

        except Exception:
            message = "Could not read provider error details"

        raise LLMProviderError(
            f"LLM provider returned HTTP {error.code}: {message}"
        ) from None

    except urllib.error.URLError:
        raise LLMProviderError(
            "Could not connect to the LLM provider"
        ) from None

    except TimeoutError:
        raise LLMProviderError(
            "LLM provider request timed out"
        ) from None

    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        if isinstance(error, ValueError) and not isinstance(
            error, json.JSONDecodeError
        ):
            raise

        raise LLMProviderError(
            "Invalid response from LLM provider"
        ) from None

