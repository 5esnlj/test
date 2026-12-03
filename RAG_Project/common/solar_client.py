"""Use Upstage Chat Completions and Embeddings through the OpenAI SDK."""

import os

UPSTAGE_BASE_URL = "https://api.upstage.ai/v1"
SOLAR_MODEL = "solar-mini4-260922"
QUERY_EMBEDDING_MODEL = "solar-embedding-2-query"
MAX_TOKENS = 256


class SolarClient:
    def __init__(self) -> None:
        key = os.getenv("UPSTAGE_API_KEY", "").strip()
        if not key or key == "YOUR_UPSTAGE_API_KEY":
            raise RuntimeError("Set the UPSTAGE_API_KEY environment variable.")
        from openai import OpenAI

        self._client = OpenAI(
            api_key=key,
            base_url=UPSTAGE_BASE_URL,
            timeout=60.0,
            max_retries=0,
        )

    def complete(self, system_prompt: str, user_prompt: str, *, temperature: float = 0) -> str:
        from openai import APIConnectionError, APIStatusError

        try:
            response = self._client.chat.completions.create(
                model=SOLAR_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=MAX_TOKENS,
                temperature=temperature,
            )
        except APIConnectionError:
            raise RuntimeError("Could not connect to Upstage Chat Completions.") from None
        except APIStatusError as error:
            raise RuntimeError(f"Upstage Chat Completions returned HTTP {error.status_code}.") from None
        return (response.choices[0].message.content or "") if response.choices else ""

    def embed_query(self, query: str) -> list[float]:
        from openai import APIConnectionError, APIStatusError

        try:
            response = self._client.embeddings.create(
                model=QUERY_EMBEDDING_MODEL,
                input=query,
            )
        except APIConnectionError:
            raise RuntimeError("Could not connect to Upstage Embeddings.") from None
        except APIStatusError as error:
            raise RuntimeError(f"Upstage Embeddings returned HTTP {error.status_code}.") from None
        if not response.data:
            raise RuntimeError("Upstage returned no query embedding.")
        return response.data[0].embedding
