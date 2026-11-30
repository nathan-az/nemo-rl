# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from typing import Any, cast

import pytest

from nemo_rl.models.generation.vllm.config import VllmConfig, parse_refit_param_filter
from nemo_rl.models.policy.utils import validate_refit_param_filter_policy_config

_FILTER = {"include_regex": r"\.self_attn\.", "exclude_regex": None}


def _megatron_policy_config(**generation_overrides: Any) -> dict:
    generation = {
        "backend": "vllm",
        "lora_refit_mode": "merged",
        "refit_transport": None,
        "refit_param_filter": _FILTER,
        "vllm_cfg": {"load_format": "auto", "precision": "bfloat16"},
    }
    generation.update(generation_overrides)
    return {"megatron_cfg": {"enabled": True}, "generation": generation}


@pytest.mark.parametrize(
    "raw", [None, {}, {"include_regex": None, "exclude_regex": None}]
)
def test_empty_filter_refits_every_weight(raw: dict | None) -> None:
    assert (
        parse_refit_param_filter(cast(VllmConfig, {"refit_param_filter": raw})) is None
    )


def test_filter_rejects_invalid_regex() -> None:
    config = cast(VllmConfig, {"refit_param_filter": {"include_regex": "("}})
    with pytest.raises(re.error):
        parse_refit_param_filter(config)


def test_filter_rejects_unknown_keys() -> None:
    config = cast(VllmConfig, {"refit_param_filter": {"include": "x"}})
    with pytest.raises(ValueError, match="include"):
        parse_refit_param_filter(config)


def test_policy_accepts_megatron_merged_collective_refit() -> None:
    validate_refit_param_filter_policy_config(cast(Any, _megatron_policy_config()))


@pytest.mark.parametrize(
    ("policy_config", "match"),
    [
        (
            {**_megatron_policy_config(), "megatron_cfg": {"enabled": False}},
            "Megatron policy",
        ),
        (_megatron_policy_config(refit_transport="nccl_reshard"), "refit_transport"),
        (
            _megatron_policy_config(
                vllm_cfg={"load_format": "dummy", "precision": "bfloat16"}
            ),
            "load_format",
        ),
        (
            _megatron_policy_config(
                vllm_cfg={"load_format": "auto", "precision": "fp8"}
            ),
            "FP8",
        ),
        (
            _megatron_policy_config(
                vllm_cfg={
                    "load_format": "auto",
                    "precision": "bfloat16",
                    "kv_cache_dtype": "fp8",
                }
            ),
            "FP8",
        ),
        (_megatron_policy_config(lora_refit_mode="native"), "merged"),
        (_megatron_policy_config(backend="sglang"), "backend=vllm"),
    ],
)
def test_policy_rejects_unsupported_partial_refit(
    policy_config: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        validate_refit_param_filter_policy_config(cast(Any, policy_config))
