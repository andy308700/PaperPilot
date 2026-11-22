import json
import time

import httpx

from .config import Settings
from .ragflow import UpstreamError


class ModelOutputError(UpstreamError):
    """Retryable output format failure, carrying safe diagnostics only."""

    def __init__(self, error_type: str, *, line=None, column=None):
        super().__init__("模型返回的 JSON 格式无效，结果未发布")
        self.format_error = {"field": "$", "type": error_type}
        if line is not None:
            self.format_error.update(line=line, column=column)


class LLMClient:
    """Provider-neutral Chat Completions protocol; no model-side tools or code execution."""

    def __init__(self, settings: Settings, transport=None):
        self.settings = settings
        self.http = httpx.Client(timeout=settings.request_timeout, transport=transport)
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.calls = 0
        self.reported_calls = 0
        self.diagnostics = []

    @property
    def usage_status(self):
        if not self.calls:
            return "not_called"
        if self.calls == self.reported_calls:
            return "reported"
        return "partial" if self.reported_calls else "unavailable"

    def close(self):
        self.http.close()

    def post(self, request_body):
        """Bounded retries for transient transport/status errors, never bad JSON."""
        for attempt in range(self.settings.llm_max_retries + 1):
            self.calls += 1
            try:
                response = self.http.post(
                    self.settings.llm_base_url.rstrip('/') + '/chat/completions',
                    headers={'Authorization': f'Bearer {self.settings.llm_api_key}'},
                    json=request_body)
                response.raise_for_status()
                self.diagnostics.append(dict(call=self.calls, attempt=attempt+1, status=response.status_code))
                return response
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                status = exc.response.status_code if isinstance(exc,httpx.HTTPStatusError) else None
                retryable = status in (429,500,502,503,504) or isinstance(exc,httpx.TransportError)
                retry = retryable and attempt < self.settings.llm_max_retries
                self.diagnostics.append(dict(call=self.calls,attempt=attempt+1,status=status,
                                             error_type=type(exc).__name__,retry=retry))
                if not retry:
                    raise
                time.sleep(1)

    def envelope_error(self, field):
        self.diagnostics.append(dict(call=self.calls,error_type='invalid_response_envelope',field=field))
        return UpstreamError(f'模型接口响应结构无效（{field}），结果未发布；请检查模型服务兼容性')

    def json(self, system: str, payload: dict) -> dict:
        s = self.settings
        if not (s.llm_base_url and s.llm_api_key and s.llm_model):
            raise UpstreamError("请配置 LLM_BASE_URL、LLM_API_KEY 和 LLM_MODEL")
        try:
            request_body = {
                "model": s.llm_model, "temperature": 0, "max_tokens": s.llm_max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system + "\nReturn only a valid JSON object."},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            }
            if s.llm_thinking:
                request_body["thinking"] = {"type": s.llm_thinking}
            response = self.post(request_body)
            body = response.json()
            if not isinstance(body,dict):
                raise self.envelope_error('body')
            usage = body.get("usage")
            if not isinstance(usage,dict):
                usage = {}
            valid_usage = {k:v for k,v in usage.items() if k in self.usage and type(v) is int and v>=0}
            if len(valid_usage)==len(self.usage):
                self.reported_calls += 1
            for key,value in valid_usage.items():
                self.usage[key] += value
            choices = body.get('choices')
            if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict):
                raise self.envelope_error('choices')
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise UpstreamError("模型输出达到 Token 上限，JSON 可能被截断；请调整 LLM_MAX_TOKENS 或支持的 LLM_THINKING 配置")
            message = choice.get('message')
            if not isinstance(message,dict):
                raise self.envelope_error('choices.message')
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise UpstreamError("模型未返回 JSON 正文；请检查模型思考模式和输出预算")
            try:
                result = json.loads(content)
            except json.JSONDecodeError as exc:
                raise ModelOutputError("invalid_json", line=exc.lineno, column=exc.colno) from exc
            if not isinstance(result, dict):
                raise ModelOutputError("expected_json_object")
            return result
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            hint = {
                400: "请求参数或 JSON 模式提示词不符合模型接口要求",
                401: "API Key 无效，请检查服务端模型配置",
                402: "模型账户余额不足，请检查账户余额",
                403: "模型访问被拒绝，请检查账户权限",
                429: "模型请求限流，请稍后重试",
            }.get(status, "模型服务暂时不可用，请稍后重试" if status >= 500 else "模型接口拒绝请求，请检查服务端配置")
            # Do not expose provider response bodies, request contents, or credentials.
            raise UpstreamError(f"模型调用失败 (HTTP {status})：{hint}") from exc
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise UpstreamError(f"模型调用或 JSON 输出失败 ({type(exc).__name__})") from exc
