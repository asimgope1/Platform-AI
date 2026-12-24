import os
import json
from typing import AsyncIterator, Dict, Any, Optional
import httpx
from platform_core.contracts.capabilities import ModelMetadata
from platform_core.contracts.requests import (
    NormalizedChatRequest,
    NormalizedChatResponse,
    NormalizedChoice,
    ChatMessage,
    UsageInfo,
    ToolCall,
    FunctionCall,
    StreamChunk,
    StreamChoice,
    StreamDelta,
)
from platform_core.contracts.providers import BaseChatAdapter
from platform_core.errors.exceptions import ProviderError


class OpenAICompatibleChatAdapter(BaseChatAdapter):
    """Adapter for any OpenAI-compatible API endpoint (OpenAI, vLLM, Together, Ollama, Groq, etc.)."""

    def __init__(self, provider_id: str, config: Dict[str, Any]):
        super().__init__(provider_id, config)
        base_url_env = config.get("base_url_env")
        api_key_env = config.get("api_key_env")

        # base_url_env may list fallbacks: "IVR_GUIDE_OLLAMA_BASE_URL,OLLAMA_BASE_URL".
        env_url = None
        for env_name in (base_url_env or "").split(","):
            env_name = env_name.strip()
            if env_name and os.getenv(env_name):
                env_url = os.getenv(env_name)
                break
        self.base_url = env_url or config.get("base_url") or "https://api.openai.com/v1"
        self.api_key = (os.getenv(api_key_env) if api_key_env else None) or config.get("api_key") or ""
        self.timeout = float(config.get("timeout_seconds", 60.0))
        self.reasoning_effort = config.get("reasoning_effort")
        self._last_offline_time = 0.0
        self._http_client: Optional[httpx.AsyncClient] = None
        self.is_ollama = "ollama" in (provider_id or "").lower() or ":11434" in (self.base_url or "")
        # Ollama's OpenAI-compatible endpoint ignores num_ctx and silently truncates long prompts
        # to the server default (often 4096), so Ollama requests use the native /api/chat endpoint.
        # Every request to one Ollama server must use the same num_ctx or the model is reloaded.
        num_ctx = os.getenv("OLLAMA_NUM_CTX") or config.get("num_ctx")
        try:
            self.num_ctx = int(num_ctx) if num_ctx else None
        except (TypeError, ValueError):
            self.num_ctx = None
        self.use_native_ollama = bool(self.is_ollama and self.num_ctx and "openrouter.ai" not in (self.base_url or "").lower())

    def _get_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            timeout_cfg = httpx.Timeout(self.timeout, connect=min(3.0, self.timeout))
            limits = httpx.Limits(max_connections=100, max_keepalive_connections=50, keepalive_expiry=60.0)
            self._http_client = httpx.AsyncClient(timeout=timeout_cfg, limits=limits)
        return self._http_client

    async def chat_completion(
        self,
        request: NormalizedChatRequest,
        model_meta: ModelMetadata,
    ) -> NormalizedChatResponse:
        import time
        # Fast failover if remote tunnel recently dropped
        if time.time() - self._last_offline_time < 30.0:
            raise ProviderError(self.provider_id, "Upstream tunnel endpoint temporarily offline (circuit breaker active)")

        if self.use_native_ollama:
            return await self._ollama_native_completion(request, model_meta)

        url = f"{self.base_url.rstrip('/')}/chat/completions"

        # Format messages according to OpenAI spec
        payload_messages = []
        for m in request.messages:
            msg_dict: Dict[str, Any] = {"role": m.role}
            if m.content is not None:
                msg_dict["content"] = m.content
            if m.tool_calls:
                msg_dict["tool_calls"] = [tc.model_dump() for tc in m.tool_calls]
            if m.tool_call_id:
                msg_dict["tool_call_id"] = m.tool_call_id
            payload_messages.append(msg_dict)

        payload: Dict[str, Any] = {
            "model": model_meta.underlying_model,
            "messages": payload_messages,
            "stream": False,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
        if request.tool_choice:
            payload["tool_choice"] = request.tool_choice
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if "ollama" in (self.provider_id or "").lower() or ":11434" in (self.base_url or ""):
            payload["keep_alive"] = -1

        try:
            client = self._get_http_client()
            res = await client.post(url, headers=self._get_headers(), json=payload)
        except Exception as exc:
            self._last_offline_time = time.time()
            raise ProviderError(self.provider_id, f"Network connection failed: {type(exc).__name__}: {exc}")

        if res.status_code >= 400:
            raise ProviderError(
                self.provider_id,
                f"Upstream returned HTTP {res.status_code}: {res.text}",
                status_code=res.status_code,
            )

        data = res.json()
        choices = []
        for c in data.get("choices", []):
            msg = c.get("message", {})
            tool_calls = None
            if "tool_calls" in msg and msg["tool_calls"]:
                tool_calls = []
                for tc in msg["tool_calls"]:
                    raw_args = tc.get("function", {}).get("arguments", "")
                    if isinstance(raw_args, dict):
                        raw_args = json.dumps(raw_args)
                    tool_calls.append(
                        ToolCall(
                            id=tc.get("id", ""),
                            type=tc.get("type", "function"),
                            function=FunctionCall(
                                name=tc.get("function", {}).get("name", ""),
                                arguments=str(raw_args or ""),
                            ),
                        )
                    )

            choices.append(
                NormalizedChoice(
                    index=c.get("index", 0),
                    message=ChatMessage(
                        role=msg.get("role", "assistant"),
                        content=msg.get("content"),
                        tool_calls=tool_calls,
                    ),
                    finish_reason=c.get("finish_reason", "stop"),
                )
            )

        usage_dict = data.get("usage", {})
        usage = UsageInfo(
            prompt_tokens=usage_dict.get("prompt_tokens", 0),
            completion_tokens=usage_dict.get("completion_tokens", 0),
            total_tokens=usage_dict.get("total_tokens", 0),
        )

        return NormalizedChatResponse(
            id=data.get("id", "chatcmpl-default"),
            model=model_meta.alias,
            created=data.get("created", 0),
            choices=choices,
            usage=usage,
            system_fingerprint=data.get("system_fingerprint"),
        )

    # ── Native Ollama (/api/chat) ────────────────────────────────────────────

    def _ollama_native_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return f"{base}/api/chat"

    def _ollama_native_payload(self, request: NormalizedChatRequest, model_meta: ModelMetadata, stream: bool) -> Dict[str, Any]:
        messages = []
        for m in request.messages:
            msg: Dict[str, Any] = {"role": m.role, "content": m.content or ""}
            if m.tool_calls:
                calls = []
                for tc in m.tool_calls:
                    args: Any = tc.function.arguments
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError:
                            args = {"raw": args}
                    calls.append({"function": {"name": tc.function.name, "arguments": args}})
                msg["tool_calls"] = calls
            messages.append(msg)
        options: Dict[str, Any] = {"num_ctx": self.num_ctx}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        payload: Dict[str, Any] = {
            "model": model_meta.underlying_model,
            "messages": messages,
            "stream": stream,
            "keep_alive": -1,
            "options": options,
        }
        if request.tools:
            payload["tools"] = request.tools
        return payload

    async def _ollama_native_completion(
        self,
        request: NormalizedChatRequest,
        model_meta: ModelMetadata,
    ) -> NormalizedChatResponse:
        import logging
        import time
        import uuid

        payload = self._ollama_native_payload(request, model_meta, stream=False)
        try:
            timeout_cfg = httpx.Timeout(self.timeout, connect=min(3.0, self.timeout))
            async with httpx.AsyncClient(timeout=timeout_cfg) as client:
                res = await client.post(self._ollama_native_url(), json=payload)
        except Exception as exc:
            self._last_offline_time = time.time()
            raise ProviderError(self.provider_id, f"Network connection failed: {type(exc).__name__}: {exc}")
        if res.status_code >= 400:
            raise ProviderError(
                self.provider_id,
                f"Upstream returned HTTP {res.status_code}: {res.text}",
                status_code=res.status_code,
            )
        data = res.json()
        msg = data.get("message", {}) or {}
        tool_calls = None
        if msg.get("tool_calls"):
            tool_calls = []
            for i, tc in enumerate(msg["tool_calls"]):
                fn = tc.get("function", {}) or {}
                raw_args = fn.get("arguments", "")
                if isinstance(raw_args, dict):
                    raw_args = json.dumps(raw_args)
                tool_calls.append(
                    ToolCall(
                        id=tc.get("id") or f"call_{i}",
                        type="function",
                        function=FunctionCall(name=fn.get("name", ""), arguments=str(raw_args or "")),
                    )
                )
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        logging.getLogger(__name__).info(
            f"[Ollama] model={model_meta.underlying_model} num_ctx={self.num_ctx} "
            f"prompt_eval={prompt_tokens} eval={completion_tokens} "
            f"prompt_ms={round((data.get('prompt_eval_duration') or 0) / 1e6)} "
            f"total_ms={round((data.get('total_duration') or 0) / 1e6)}"
        )
        return NormalizedChatResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            model=model_meta.alias,
            created=int(time.time()),
            choices=[
                NormalizedChoice(
                    index=0,
                    message=ChatMessage(role=msg.get("role", "assistant"), content=msg.get("content"), tool_calls=tool_calls),
                    finish_reason="tool_calls" if tool_calls else (data.get("done_reason") or "stop"),
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def _ollama_native_stream(
        self,
        request: NormalizedChatRequest,
        model_meta: ModelMetadata,
    ) -> AsyncIterator[StreamChunk]:
        payload = self._ollama_native_payload(request, model_meta, stream=True)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", self._ollama_native_url(), json=payload) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise ProviderError(
                        self.provider_id,
                        f"Upstream returned HTTP {response.status_code}: {body.decode('utf-8', errors='ignore')}",
                        status_code=response.status_code,
                    )
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    msg = obj.get("message", {}) or {}
                    done = bool(obj.get("done"))
                    yield StreamChunk(
                        id="chatcmpl-stream",
                        model=model_meta.alias,
                        created=0,
                        choices=[
                            StreamChoice(
                                index=0,
                                delta=StreamDelta(role=msg.get("role"), content=msg.get("content")),
                                finish_reason=(obj.get("done_reason") or "stop") if done else None,
                            )
                        ],
                    )
                    if done:
                        break

    async def stream_chat_completion(
        self,
        request: NormalizedChatRequest,
        model_meta: ModelMetadata,
    ) -> AsyncIterator[StreamChunk]:
        if self.use_native_ollama:
            async for chunk in self._ollama_native_stream(request, model_meta):
                yield chunk
            return

        url = f"{self.base_url.rstrip('/')}/chat/completions"

        payload_messages = []
        for m in request.messages:
            msg_dict: Dict[str, Any] = {"role": m.role}
            if m.content is not None:
                msg_dict["content"] = m.content
            if m.tool_calls:
                msg_dict["tool_calls"] = [tc.model_dump() for tc in m.tool_calls]
            if m.tool_call_id:
                msg_dict["tool_call_id"] = m.tool_call_id
            payload_messages.append(msg_dict)

        payload: Dict[str, Any] = {
            "model": model_meta.underlying_model,
            "messages": payload_messages,
            "stream": True,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools

        client = self._get_http_client()
        async with client.stream("POST", url, headers=self._get_headers(), json=payload) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise ProviderError(
                    self.provider_id,
                    f"Upstream returned HTTP {response.status_code}: {body.decode('utf-8', errors='ignore')}",
                    status_code=response.status_code,
                )

            async for line in response.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[len("data: ") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk_dict = json.loads(data_str)
                    choices = []
                    for c in chunk_dict.get("choices", []):
                        delta_dict = c.get("delta", {})
                        choices.append(
                            StreamChoice(
                                index=c.get("index", 0),
                                delta=StreamDelta(
                                    role=delta_dict.get("role"),
                                    content=delta_dict.get("content"),
                                    tool_calls=delta_dict.get("tool_calls"),
                                ),
                                finish_reason=c.get("finish_reason"),
                            )
                        )
                    yield StreamChunk(
                        id=chunk_dict.get("id", "chatcmpl-stream"),
                        model=model_meta.alias,
                        created=chunk_dict.get("created", 0),
                        choices=choices,
                    )
                except json.JSONDecodeError:
                    continue
