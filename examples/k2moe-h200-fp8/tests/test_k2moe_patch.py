# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the k2moe (pre-release K2-Horizon) vLLM patch.

Run inside the image (no GPU needed):

    K2MOE_MODEL=/model python3 -m pytest -q /opt/k2moe/tests

``K2MOE_MODEL`` must point at a directory holding the checkpoint's
``config.json`` and tokenizer files (weights are not read).
"""

import json
import os
from types import SimpleNamespace

import pytest

MODEL = os.environ.get("K2MOE_MODEL", "/model")
pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(MODEL, "config.json")),
    reason=f"checkpoint config not found under {MODEL}",
)


# ----------------------------------------------------------------- config
def test_config_resolves_to_k2horizon_without_remote_code():
    from vllm.transformers_utils.config import get_config
    from vllm.transformers_utils.configs.k2_horizon import K2HorizonConfig

    cfg = get_config(MODEL, trust_remote_code=False)
    assert isinstance(cfg, K2HorizonConfig)
    assert cfg.architectures == ["XllmForCausalLM"]
    assert cfg.rope_parameters["rope_theta"] == pytest.approx(1e7)
    assert cfg.rope_parameters["rope_type"] == "default"
    assert cfg.rope_head_dim == 64
    assert cfg.mova_num_experts == 0
    assert cfg.mova_num_experts_per_tok == 0
    assert cfg.attention_gate_func is None
    assert cfg.num_experts == 192 and cfg.num_shared_experts == 1
    assert cfg.router_score_func == "sigmoid"
    assert cfg.router_scaling_factor == pytest.approx(2.5)
    assert cfg.mlp_only_layers == [0, 1, 2]
    assert cfg.moe_gate_bias is True


def test_config_accepts_released_schema():
    """The same class must load the released K2-Horizon config schema."""
    from vllm.transformers_utils.configs.k2_horizon import K2HorizonConfig

    raw = json.load(open(os.path.join(MODEL, "config.json")))
    raw.update(
        {
            "architectures": ["K2HorizonForCausalLM"],
            "model_type": "k2_horizon",
            "rope_parameters": {"rope_theta": 1e7, "rope_type": "default"},
            "mova_num_experts": 0,
            "attention_gate_func": None,
        }
    )
    raw.pop("rope_theta")
    raw.pop("rope_scaling")
    cfg = K2HorizonConfig(**raw)
    assert cfg.rope_parameters == {"rope_theta": 1e7, "rope_type": "default"}


def test_registry_maps_xllm_to_k2horizon():
    from vllm.model_executor.models.registry import ModelRegistry

    assert "XllmForCausalLM" in ModelRegistry.get_supported_archs()
    cls = ModelRegistry._try_load_model_cls("XllmForCausalLM")
    assert cls is not None and cls.__name__ == "K2HorizonForCausalLM"


# ------------------------------------------------------------ tokenizer
@pytest.fixture(scope="module")
def tokenizer():
    from vllm.tokenizers import get_tokenizer

    return get_tokenizer(MODEL)


def _chat_request(**chat_template_kwargs):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    return ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        chat_template_kwargs=chat_template_kwargs or None,
    )


# ----------------------------------------------------- reasoning parser
def test_reasoning_parser_detects_unprefixed_think_tokens(tokenizer):
    from vllm.reasoning import ReasoningParserManager

    for name in ("k2_horizon", "k2_v3"):
        cls = ReasoningParserManager.get_reasoning_parser(name)
        parser = cls(tokenizer)
        assert parser.start_token == "<think>"
        assert parser.end_token == "</think>"
        assert parser.start_token_id == 250029
        assert parser.end_token_id == 250030
        assert parser._TOOL_CALLS_START == "<tool_call>"


@pytest.mark.parametrize(
    "effort,start,end,sid",
    [
        ("high", "<think>", "</think>", 250029),
        ("medium", "<think_fast>", "</think_fast>", 250050),
        ("low", "<think_faster>", "</think_faster>", 250052),
    ],
)
def test_reasoning_parser_effort_levels(tokenizer, effort, start, end, sid):
    from vllm.reasoning.k2_horizon_reasoning_parser import K2HorizonReasoningParser

    parser = K2HorizonReasoningParser(
        tokenizer, chat_template_kwargs={"reasoning_effort": effort}
    )
    assert (parser.start_token, parser.end_token) == (start, end)
    assert parser.start_token_id == sid


def test_reasoning_parser_splits_output(tokenizer):
    from vllm.reasoning.k2_horizon_reasoning_parser import K2HorizonReasoningParser

    parser = K2HorizonReasoningParser(tokenizer)
    # Template already emitted "<think>\n"; the model continues from there.
    reasoning, content = parser.extract_reasoning(
        "Let me think.\n</think>\nTokyo.", _chat_request()
    )
    assert reasoning == "Let me think.\n"
    assert content == "\nTokyo."
    # Tool call without an explicit </think>: everything before is reasoning.
    reasoning, content = parser.extract_reasoning(
        'plan\n<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>',
        _chat_request(),
    )
    assert reasoning == "plan\n"
    assert content.startswith("<tool_call>")


@pytest.mark.parametrize(
    "effort,closing",
    [("low", "</think>"), ("high", "</think_faster>"), ("medium", "</think>")],
)
def test_reasoning_parser_accepts_any_end_tag(tokenizer, effort, closing):
    """Observed on B300 at 520k ctx: prompt opened <think_faster>, model closed </think>."""
    from vllm.reasoning.k2_horizon_reasoning_parser import K2HorizonReasoningParser

    parser = K2HorizonReasoningParser(
        tokenizer, chat_template_kwargs={"reasoning_effort": effort}
    )
    reasoning, content = parser.extract_reasoning(
        f"trace\n{closing}\nPINEAPPLE-7731\n", _chat_request()
    )
    assert reasoning == "trace\n"
    assert content == "\nPINEAPPLE-7731\n"
    # token-id based checks used by the engine
    closing_id = tokenizer.get_vocab()[closing]
    ids = [11, 22, closing_id, 33, 44]
    assert parser.is_reasoning_end(ids)
    assert parser.extract_content_ids(ids) == [33, 44]
    # streaming: the closing tag arriving in pieces still splits correctly
    parser = K2HorizonReasoningParser(
        tokenizer, chat_template_kwargs={"reasoning_effort": effort}
    )
    out = []
    for piece in ["trace\n", closing[:3], closing[3:], "\nPINE", "APPLE-7731\n"]:
        d = parser.extract_reasoning_streaming("", "", piece, [], [], [])
        if d is not None:
            out.append((d.reasoning or "", d.content or ""))
    assert "".join(r for r, _ in out) == "trace\n"
    assert "".join(c for _, c in out) == "\nPINEAPPLE-7731\n"


def test_reasoning_parser_keeps_released_token_family():
    """A tokenizer with <ifm|think> tokens still selects the released family."""
    from vllm.reasoning.k2_horizon_reasoning_parser import K2HorizonReasoningParser

    vocab = {
        "<ifm|think>": 1,
        "</ifm|think>": 2,
        "<ifm|think_fast>": 3,
        "</ifm|think_fast>": 4,
        "<ifm|think_faster>": 5,
        "</ifm|think_faster>": 6,
        "<ifm|tool_calls>": 7,
    }
    fake = SimpleNamespace(get_vocab=lambda: vocab)
    parser = K2HorizonReasoningParser(fake)
    assert parser.start_token == "<ifm|think>"
    assert parser._TOOL_CALLS_START == "<ifm|tool_calls>"
    assert parser._tool_calls_start_id == 7


# ---------------------------------------------------------- tool parser
def _calls(result):
    return [(c.function.name, json.loads(c.function.arguments)) for c in result.tool_calls]


def test_multi_format_registered(tokenizer):
    from vllm.tool_parsers import ToolParserManager

    cls = ToolParserManager.get_tool_parser("multi_format")
    assert cls.__name__ == "MultiFormatToolParser"
    assert ToolParserManager.get_tool_parser("hermes") is not None


def test_multi_format_default_is_hermes(tokenizer):
    from vllm.tool_parsers.multi_format_tool_parser import MultiFormatToolParser

    parser = MultiFormatToolParser(tokenizer)
    out = 'Sure.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'
    res = parser.extract_tool_calls(out, _chat_request())
    assert res.tools_called
    assert _calls(res) == [("get_weather", {"city": "Tokyo"})]
    assert res.content.strip() == "Sure."


@pytest.mark.parametrize(
    "fmt,output,expected",
    [
        (
            "qwen3",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            [("get_weather", {"city": "Tokyo", "days": 3})],
        ),
        (
            "minimax",
            '<tool_calls>\n<invoke name="get_weather">\n<parameter name="city">Tokyo</parameter>\n'
            '<parameter name="days">3</parameter>\n</invoke>\n</tool_calls>',
            [("get_weather", {"city": "Tokyo", "days": 3})],
        ),
        (
            "dsv32",
            '<tool_calls>\n<invoke name="get_weather">\n<parameter name="city" string="true">42</parameter>\n'
            '<parameter name="days" string="false">3</parameter>\n</invoke>\n</tool_calls>',
            [("get_weather", {"city": "42", "days": 3})],
        ),
        (
            "glm",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value>"
            "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
            [("get_weather", {"city": "Tokyo", "days": 3})],
        ),
        (
            "gptoss",
            '<tool_call>to=functions.get_weather json\n{"city": "Tokyo", "days": 3}\n</tool_call>',
            [("get_weather", {"city": "Tokyo", "days": 3})],
        ),
        (
            "python",
            '<tool_call>\nget_weather(city="Tokyo", days=3, verbose=True)\n</tool_call>',
            [("get_weather", {"city": "Tokyo", "days": 3, "verbose": True})],
        ),
    ],
)
def test_multi_format_formats(tokenizer, fmt, output, expected):
    from vllm.tool_parsers.multi_format_tool_parser import MultiFormatToolParser

    parser = MultiFormatToolParser(tokenizer)
    res = parser.extract_tool_calls(output, _chat_request(tool_format=fmt))
    assert res.tools_called, res
    assert _calls(res) == expected


def test_multi_format_no_tool_calls(tokenizer):
    from vllm.tool_parsers.multi_format_tool_parser import MultiFormatToolParser

    parser = MultiFormatToolParser(tokenizer)
    for fmt in ("default", "qwen3", "minimax", "glm", "gptoss", "python"):
        res = parser.extract_tool_calls("Plain answer.", _chat_request(tool_format=fmt))
        assert not res.tools_called and res.content == "Plain answer."


def test_multi_format_rejects_unknown_format(tokenizer):
    from vllm.tool_parsers.multi_format_tool_parser import MultiFormatToolParser

    parser = MultiFormatToolParser(tokenizer)
    with pytest.raises(ValueError):
        parser.extract_tool_calls("x", _chat_request(tool_format="nope"))


# ------------------------------------------------------------ FP8 checkpoint
FP8_MODEL = os.environ.get("K2MOE_FP8_MODEL", "/model-fp8")
fp8_only = pytest.mark.skipif(
    not os.path.exists(os.path.join(FP8_MODEL, "config.json")),
    reason=f"FP8 checkpoint config not found under {FP8_MODEL}",
)


@fp8_only
def test_fp8_config_resolves_with_quantization():
    from vllm.transformers_utils.config import get_config
    from vllm.transformers_utils.configs.k2_horizon import K2HorizonConfig

    cfg = get_config(FP8_MODEL, trust_remote_code=False)
    assert isinstance(cfg, K2HorizonConfig)
    assert cfg.architectures == ["XllmForCausalLM"]
    q = cfg.quantization_config
    assert q["quant_method"] == "compressed-tensors"
    g = q["config_groups"]["group_0"]
    assert g["weights"]["strategy"] == "block" and g["weights"]["block_structure"] == [128, 128]
    assert g["input_activations"]["strategy"] == "group" and g["input_activations"]["group_size"] == 128
    assert g["input_activations"]["dynamic"] is True
    # routed experts only: attention, router, shared experts, dense layers 0-2, lm_head stay bf16
    ignore = set(q["ignore"])
    assert "lm_head" in ignore
    assert "model.layers.3.mlp.gate" in ignore
    assert "model.layers.3.mlp.shared_experts.gate_proj" in ignore
    assert "model.layers.0.mlp.gate_proj" in ignore
    assert "model.layers.60.self_attn.q_proj" in ignore
    assert not any(".mlp.experts." in name for name in ignore)
    # expert intermediate size must be block-divisible when experts are whole (EP)
    assert cfg.moe_intermediate_size % 128 == 0 and cfg.hidden_size % 128 == 0
    # ... but not when split 8-way under TP, hence --enable-expert-parallel
    assert (cfg.moe_intermediate_size // 8) % 128 != 0


@fp8_only
def test_fp8_vllm_quant_config_parses():
    """vLLM's compressed-tensors config must accept this checkpoint's scheme."""
    import json

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    raw = json.load(open(os.path.join(FP8_MODEL, "config.json")))["quantization_config"]
    qc = CompressedTensorsConfig.from_config(raw)
    assert qc.get_name() == "compressed-tensors"
    assert "lm_head" in qc.ignore
    assert "model.layers.3.mlp.shared_experts.down_proj" in qc.ignore
    scheme = qc.target_scheme_map["Linear"]
    assert str(scheme["weights"].strategy).endswith("block")
    assert list(scheme["weights"].block_structure) == [128, 128]
    assert str(scheme["input_activations"].strategy).endswith("group")
    assert scheme["input_activations"].dynamic is True


@fp8_only
def test_fp8_index_covers_expert_scales():
    import json

    idx = json.load(open(os.path.join(FP8_MODEL, "model.safetensors.index.json")))
    names = idx["weight_map"]
    experts = [n for n in names if ".mlp.experts." in n]
    weights = [n for n in experts if n.endswith(".weight")]
    scales = [n for n in experts if n.endswith(".weight_scale")]
    assert len(weights) == 58 * 192 * 3 and len(scales) == len(weights)
    assert not any(".shared_experts." in n and n.endswith("_scale") for n in names)
    assert idx["metadata"]["total_size"] == 390555535104


# ------------------------------------------------------------ MoE oracle
def test_trtllm_bf16_moe_rejects_float16():
    """--dtype float16 on B300 used to crash after weight loading because the
    MoE oracle picked FlashInfer TRTLLM (bf16-only). It must now be skipped."""
    import torch

    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
        TrtLlmBf16ExpertsMonolithic,
    )

    cfg = SimpleNamespace(in_dtype=torch.float16, num_experts=192)
    supported, reason = TrtLlmBf16ExpertsMonolithic.is_supported_config(
        TrtLlmBf16ExpertsMonolithic, cfg, None, None, None
    )
    assert supported is False
    assert "bfloat16" in reason and "float16" in reason


# ------------------------------------------------------- chat template
def test_chat_template_autoloaded_and_opens_think(tokenizer):
    """vLLM must pick up chat_template.jinja from the checkpoint directory."""
    template = getattr(tokenizer, "chat_template", None)
    # transformers>=5 loads chat_template.jinja from the model dir automatically.
    assert template, "tokenizer did not auto-load chat_template.jinja"
    assert "<think_faster>" in template
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    assert rendered.endswith("<|im_start|>assistant\n<think_faster>\n")
