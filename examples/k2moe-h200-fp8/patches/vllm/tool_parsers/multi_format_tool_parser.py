# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tool parser for pre-release K2-Horizon (``xllm``) chat templates.

Those templates pick the tool-call syntax from ``chat_template_kwargs["tool_format"]``
(``default`` | ``qwen3`` | ``minimax`` | ``glm`` | ``dsv32`` | ``gptoss`` | ``python``).
This parser dispatches on the same kwarg, read from the request:

* ``default`` (Hermes ``<tool_call>{json}</tool_call>``) is delegated to the
  built-in Hermes parser, including streaming;
* every other format is parsed non-streaming only. In streaming mode the
  tool-call text is passed through as plain content.

Ported from the earlier ``k2moe-vllm-image`` to the vLLM 0.33 tool-parser API.
"""

import ast
import json
from collections.abc import Sequence
from typing import Any

import regex as re

from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

logger = init_logger(__name__)

ToolParserRequest = ChatCompletionRequest | ResponsesRequest


class MultiFormatToolParser(ToolParser):
    """Tool parser that dispatches on ``chat_template_kwargs['tool_format']``."""

    _SUPPORTED_TOOL_FORMATS = frozenset(
        {"default", "qwen3", "minimax", "glm", "dsv32", "gptoss", "python"}
    )

    _MINIMAX_START_TOKEN = "<tool_calls>"
    _MINIMAX_BLOCK_REGEX = re.compile(r"<tool_calls>(.*?)</tool_calls>", re.DOTALL)
    _MINIMAX_INVOKE_REGEX = re.compile(
        r'<invoke\s+name="([^"]+)"\s*>(.*?)</invoke>', re.DOTALL
    )
    _MINIMAX_PARAMETER_REGEX = re.compile(
        r'<parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>(.*?)</parameter>',
        re.DOTALL,
    )

    _GPTOSS_BLOCK_REGEX = re.compile(
        r"<tool_call>\s*(?:assistant\s+)?to=functions\.(\S+?)"
        r"(?:\s+json)?\s*\n(.*?)\n?\s*</tool_call>",
        re.DOTALL,
    )

    _TOOL_CALL_BLOCK_REGEX = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
    _GLM_ARG_REGEX = re.compile(
        r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL
    )
    _QWEN3_FUNCTION_REGEX = re.compile(
        r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL
    )
    _QWEN3_PARAMETER_REGEX = re.compile(
        r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL
    )

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
    ) -> None:
        super().__init__(tokenizer, tools)
        self._hermes = Hermes2ProToolParser(tokenizer, tools)

    # ------------------------------------------------------------------ utils
    @classmethod
    def _request_tool_format(cls, request: ToolParserRequest | None) -> str:
        chat_template_kwargs = (
            getattr(request, "chat_template_kwargs", None) or {}
        )
        tool_format = chat_template_kwargs.get("tool_format") or "default"
        if not isinstance(tool_format, str) or tool_format not in (
            cls._SUPPORTED_TOOL_FORMATS
        ):
            supported = ", ".join(sorted(cls._SUPPORTED_TOOL_FORMATS))
            raise ValueError(
                f"Unsupported tool_format {tool_format!r}. "
                f"Supported values: {supported}."
            )
        return tool_format

    @staticmethod
    def _no_tool_calls(model_output: str) -> ExtractedToolCallInformation:
        return ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content=model_output
        )

    @staticmethod
    def _json_or_string(value: str) -> Any:
        value = value.strip()
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    @staticmethod
    def _prefix_content(model_output: str, first_tool_index: int | None) -> str | None:
        if first_tool_index is None or first_tool_index <= 0:
            return None
        content = model_output[:first_tool_index]
        return content if content.strip() else None

    @staticmethod
    def _tool_call(function_name: str, arguments: dict[str, Any]) -> ToolCall:
        return ToolCall(
            type="function",
            function=FunctionCall(
                name=function_name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
        )

    @staticmethod
    def _arg_is_string(
        tool_name: str,
        arg_name: str,
        tools: Sequence[Any] | None,
    ) -> bool:
        """Whether the tool schema declares ``arg_name`` as a plain string."""
        if not tools:
            return False
        for tool in tools:
            function = getattr(tool, "function", None)
            if function is None or getattr(function, "name", None) != tool_name:
                continue
            parameters = getattr(function, "parameters", None) or {}
            arg_type = parameters.get("properties", {}).get(arg_name, {}).get("type")
            return arg_type == "string"
        return False

    # -------------------------------------------------------------- interface
    def adjust_request(self, request: ToolParserRequest) -> ToolParserRequest:
        tool_format = self._request_tool_format(request)
        if tool_format == "default":
            return self._hermes.adjust_request(request)
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            # The <tool_call>/<tool_calls> markers are special tokens in this
            # tokenizer; keep them in the decoded text so they can be parsed.
            request.skip_special_tokens = False
        return request

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        tool_format = self._request_tool_format(request)
        if tool_format == "default":
            return self._hermes.extract_tool_calls(model_output, request)

        try:
            if tool_format == "qwen3":
                return self._extract_qwen3_tool_calls(model_output)
            if tool_format == "minimax":
                return self._extract_minimax_tool_calls(model_output, typed=False)
            if tool_format == "dsv32":
                return self._extract_minimax_tool_calls(model_output, typed=True)
            if tool_format == "glm":
                return self._extract_glm_tool_calls(model_output, request)
            if tool_format == "gptoss":
                return self._extract_gptoss_tool_calls(model_output)
            if tool_format == "python":
                return self._extract_python_tool_calls(model_output)
        except Exception:
            logger.exception(
                "Error extracting tool calls for tool_format=%s.", tool_format
            )
        return self._no_tool_calls(model_output)

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        if self._request_tool_format(request) == "default":
            return self._hermes.extract_tool_calls_streaming(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
                request,
            )
        # Non-default formats: no incremental parsing; stream as content.
        return DeltaMessage(content=delta_text) if delta_text else None

    # ---------------------------------------------------------------- formats
    def _extract_qwen3_tool_calls(self, model_output: str) -> ExtractedToolCallInformation:
        blocks = list(self._TOOL_CALL_BLOCK_REGEX.finditer(model_output))
        if not blocks:
            return self._no_tool_calls(model_output)
        tool_calls: list[ToolCall] = []
        for block in blocks:
            for name, body in self._QWEN3_FUNCTION_REGEX.findall(block.group(1)):
                arguments = {
                    key: self._json_or_string(value)
                    for key, value in self._QWEN3_PARAMETER_REGEX.findall(body)
                }
                tool_calls.append(self._tool_call(name, arguments))
        if not tool_calls:
            return self._no_tool_calls(model_output)
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=self._prefix_content(model_output, blocks[0].start()),
        )

    def _extract_minimax_tool_calls(
        self, model_output: str, *, typed: bool
    ) -> ExtractedToolCallInformation:
        if self._MINIMAX_START_TOKEN not in model_output:
            return self._no_tool_calls(model_output)
        tool_calls: list[ToolCall] = []
        for block in self._MINIMAX_BLOCK_REGEX.findall(model_output):
            for function_name, invoke_body in self._MINIMAX_INVOKE_REGEX.findall(block):
                arguments: dict[str, Any] = {}
                for name, string_flag, value in self._MINIMAX_PARAMETER_REGEX.findall(
                    invoke_body
                ):
                    if typed and string_flag == "true":
                        arguments[name] = value
                    else:
                        arguments[name] = self._json_or_string(value)
                tool_calls.append(self._tool_call(function_name, arguments))
        if not tool_calls:
            return self._no_tool_calls(model_output)
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=self._prefix_content(
                model_output, model_output.find(self._MINIMAX_START_TOKEN)
            ),
        )

    def _extract_gptoss_tool_calls(self, model_output: str) -> ExtractedToolCallInformation:
        matches = list(self._GPTOSS_BLOCK_REGEX.finditer(model_output))
        if not matches:
            return self._no_tool_calls(model_output)
        tool_calls = [
            self._tool_call(match.group(1), json.loads(match.group(2).strip()))
            for match in matches
        ]
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=self._prefix_content(model_output, matches[0].start()),
        )

    @staticmethod
    def _deserialize_glm_value(value: str) -> Any:
        value = value.strip()
        try:
            return json.loads(value)
        except Exception:
            pass
        try:
            return ast.literal_eval(value)
        except Exception:
            pass
        return value

    def _extract_glm_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        matches = list(self._TOOL_CALL_BLOCK_REGEX.finditer(model_output))
        if not matches:
            return self._no_tool_calls(model_output)
        tools: Sequence[ChatCompletionToolsParam] | None = getattr(request, "tools", None)
        tool_calls: list[ToolCall] = []
        for match in matches:
            block = match.group(1)
            first_arg_idx = block.find("<arg_key>")
            if first_arg_idx == -1:
                function_name = block.strip()
                arguments: dict[str, Any] = {}
            else:
                function_name = block[:first_arg_idx].strip()
                arguments = {}
                for key, value in self._GLM_ARG_REGEX.findall(block[first_arg_idx:]):
                    arg_key, arg_value = key.strip(), value.strip()
                    if not self._arg_is_string(function_name, arg_key, tools):
                        arg_value = self._deserialize_glm_value(arg_value)
                    arguments[arg_key] = arg_value
            if function_name:
                tool_calls.append(self._tool_call(function_name, arguments))
        if not tool_calls:
            return self._no_tool_calls(model_output)
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=self._prefix_content(model_output, matches[0].start()),
        )

    @staticmethod
    def _python_value(val: ast.expr) -> Any:
        get = MultiFormatToolParser._python_value
        if isinstance(val, ast.Constant):
            return val.value
        if isinstance(val, ast.Name):
            if val.id in {"true", "True"}:
                return True
            if val.id in {"false", "False"}:
                return False
            if val.id in {"null", "None"}:
                return None
        if isinstance(val, ast.Dict):
            if not all(isinstance(k, ast.Constant) for k in val.keys):
                raise ValueError("Dict tool call arguments must have literal keys")
            return {k.value: get(v) for k, v in zip(val.keys, val.values)}  # type: ignore[union-attr]
        if isinstance(val, (ast.List, ast.Tuple)):
            return [get(v) for v in val.elts]
        if (
            isinstance(val, ast.UnaryOp)
            and isinstance(val.op, (ast.USub, ast.UAdd))
            and isinstance(val.operand, ast.Constant)
            and isinstance(val.operand.value, (int, float))
        ):
            operand = val.operand.value
            return -operand if isinstance(val.op, ast.USub) else operand
        raise ValueError("Tool call arguments must be literals")

    def _extract_python_tool_calls(self, model_output: str) -> ExtractedToolCallInformation:
        blocks = self._TOOL_CALL_BLOCK_REGEX.findall(model_output)
        if not blocks:
            return self._no_tool_calls(model_output)
        tool_calls: list[ToolCall] = []
        for block in blocks:
            module = ast.parse(block.strip())
            for statement in module.body:
                if not isinstance(statement, ast.Expr) or not isinstance(
                    statement.value, ast.Call
                ):
                    raise ValueError(
                        "Expected Python function call(s) inside <tool_call> tags."
                    )
                call = statement.value
                if not isinstance(call.func, ast.Name):
                    raise ValueError("Invalid tool call name")
                arguments = {
                    keyword.arg: self._python_value(keyword.value)
                    for keyword in call.keywords
                }
                tool_calls.append(self._tool_call(call.func.id, arguments))
        if not tool_calls:
            return self._no_tool_calls(model_output)
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=self._prefix_content(model_output, model_output.find("<tool_call>")),
        )
