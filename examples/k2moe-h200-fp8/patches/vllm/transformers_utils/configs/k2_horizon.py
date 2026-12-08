# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2-Horizon model configuration.

A vLLM-side copy of ``configuration_k2_horizon.py`` shipped with
``IFM/K2-Horizon-375B-A23B`` so that the model can be served without
``--trust-remote-code``. It additionally accepts pre-release K2-Horizon
checkpoints (``model_type: "xllm"``, e.g. ``K2P-LLM/k2moe375B-*``) that were
saved with transformers < 5:

* top-level ``rope_theta`` / ``rope_scaling`` are folded into
  ``rope_parameters``;
* fields introduced later (``mova_num_experts``, ``mova_num_experts_per_tok``,
  ``attention_gate_func``) default to "off".

The weights and architecture of the two config schemas are identical.
"""

from typing import Any

from transformers.configuration_utils import PreTrainedConfig


class K2HorizonConfig(PreTrainedConfig):
    model_type = "k2_horizon"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 4,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        rope_parameters: dict[str, Any] | None = None,
        attention_bias: bool = False,
        use_sliding_window: bool = False,
        sliding_window: int | None = 4096,
        attention_dropout: float = 0.0,
        decoder_sparse_step: int = 1,
        moe_intermediate_size: int = 768,
        num_experts_per_tok: int = 8,
        num_experts: int = 128,
        norm_topk_prob: bool = False,
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.001,
        mlp_only_layers: list[int] | None = None,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        head_dim: int = 128,
        query_key_norm: bool = True,
        moe_gate_bias: bool = False,
        layernorm_num_groups: int = 1,
        num_shared_experts: int = 0,
        router_score_func: str = "softmax",
        router_scaling_factor: float | None = 1.0,
        rope_head_dim: int | None = None,
        attention_gate_func: str | None = None,
        mova_num_experts: int = 0,
        mova_num_experts_per_tok: int = 0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if use_sliding_window else None
        self.attention_dropout = attention_dropout

        # RoPE: accept both the transformers>=5 ``rope_parameters`` dict and
        # the legacy top-level ``rope_theta`` / ``rope_scaling`` pair.
        legacy_rope_scaling = kwargs.pop("rope_scaling", None)
        legacy_rope_theta = kwargs.pop("rope_theta", None)
        rope_parameters = dict(rope_parameters or legacy_rope_scaling or {})
        if "rope_type" not in rope_parameters:
            rope_parameters["rope_type"] = rope_parameters.pop("type", "default")
        if "rope_theta" not in rope_parameters:
            rope_parameters["rope_theta"] = (
                legacy_rope_theta if legacy_rope_theta is not None else 10000.0
            )
        self.rope_parameters = rope_parameters

        # MoE
        self.decoder_sparse_step = decoder_sparse_step
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.num_experts = num_experts
        self.norm_topk_prob = norm_topk_prob
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.mlp_only_layers = [] if mlp_only_layers is None else mlp_only_layers

        # K2-Horizon specific
        self.head_dim = head_dim
        self.query_key_norm = query_key_norm
        self.moe_gate_bias = moe_gate_bias
        self.layernorm_num_groups = layernorm_num_groups
        self.num_shared_experts = num_shared_experts
        self.router_score_func = router_score_func
        self.router_scaling_factor = (
            1.0 if router_scaling_factor is None else router_scaling_factor
        )
        self.rope_head_dim = rope_head_dim
        self.attention_gate_func = attention_gate_func
        self.mova_num_experts = mova_num_experts
        self.mova_num_experts_per_tok = mova_num_experts_per_tok

        # The class attribute decides the model type; a stale "xllm" value from
        # a pre-release checkpoint must not shadow it on the instance.
        kwargs.pop("model_type", None)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["K2HorizonConfig"]
