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
"""GraphWalks (openai/graphwalks) long-context environment.

The reward is the set F1 between the node list on the response's last
``Final Answer: [...]`` line and the ground truth, following the reference
grader in the dataset card. A response without a parsable final line earns 0.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

import ray
import torch
from pydantic import BaseModel

from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn
from nemo_rl.environments.metrics import calculate_pass_rate_per_prompt

_SPECIAL = re.compile(r"<\|[^|>]*\|>")
_LIST = re.compile(r"\[([^\[\]]*)\]")


class GraphWalksEnvConfig(BaseModel, extra="allow"):
    num_workers: int = 1
    # "last_line" follows the reference grader strictly. "last_marker" accepts the
    # last "Final Answer:" anywhere, which tolerates trailing channel/footer tokens.
    parse_mode: str = "last_marker"


class GraphWalksMetadata(TypedDict):
    ground_truth: str  # JSON list of node ids


def extract_answer(response: str, parse_mode: str = "last_marker") -> list[str] | None:
    """Return the node list on the final answer line, or None if it is unparsable."""
    text = _SPECIAL.sub("\n", response).rstrip()
    if parse_mode == "last_line":
        line = text.split("\n")[-1] if text else ""
        if "Final Answer:" not in line:
            return None
    else:
        idx = text.rfind("Final Answer:")
        if idx < 0:
            return None
        line = text[idx:].split("\n")[0]
    m = _LIST.search(line)
    if m is None:
        return None
    return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]


def graphwalks_f1(
    response: str, truth: list[str], parse_mode: str = "last_marker"
) -> tuple[float, bool]:
    pred = extract_answer(response, parse_mode)
    if pred is None:
        return 0.0, False
    p, t = set(pred), set(truth)
    if not p and not t:
        return 1.0, True
    overlap = len(p & t)
    if overlap == 0:
        return 0.0, True
    recall, precision = overlap / len(t), overlap / len(p)
    return 2 * precision * recall / (precision + recall), True


@ray.remote(
    max_restarts=-1, max_task_retries=-1, max_concurrency=1000
)  # pragma: no cover
class GraphWalksEnvironment(EnvironmentInterface[GraphWalksMetadata]):
    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = GraphWalksEnvConfig.model_validate(cfg or {})

    def shutdown(self) -> None:
        pass

    def step(
        self,
        message_log_batch: list[LLMMessageLogType],
        metadata: list[GraphWalksMetadata],
    ) -> EnvironmentReturn[GraphWalksMetadata]:
        rewards, answers = [], []
        for conversation, meta in zip(message_log_batch, metadata):
            response = "".join(
                str(m["content"]) for m in conversation if m["role"] == "assistant"
            )
            truth = json.loads(meta["ground_truth"])
            f1, parsed = graphwalks_f1(response, truth, self.cfg.parse_mode)
            rewards.append(f1)
            answers.append(
                json.dumps(extract_answer(response, self.cfg.parse_mode))
                if parsed
                else None
            )
        observations = [
            {"role": "environment", "content": f"Environment: f1={r:.3f}"}
            for r in rewards
        ]
        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        return EnvironmentReturn(
            observations=observations,
            metadata=metadata,
            next_stop_strings=[None] * len(message_log_batch),
            rewards=rewards_t,
            terminateds=torch.ones_like(rewards_t),
            answers=answers,
        )

    def global_post_process_and_metrics(
        self, batch: BatchedDataDict[Any]
    ) -> tuple[BatchedDataDict[Any], dict[str, float | int]]:
        rewards = batch["rewards"] * batch["is_end"]
        gen_len = (batch["generation_lengths"] - batch["prompt_lengths"]).float()
        metrics = {
            "accuracy": rewards.mean().item(),  # mean F1
            "exact_match": (rewards == 1).float().mean().item(),
            "pass@samples_per_prompt": calculate_pass_rate_per_prompt(
                batch["text"], (rewards == 1).float()
            ),
            "fraction_of_samples_properly_ended": batch["is_end"].float().mean().item(),
            "num_problems_in_batch": batch["is_end"].shape[0],
            "generation_lengths": batch["generation_lengths"].float().mean().item(),
            "prompt_lengths": batch["prompt_lengths"].float().mean().item(),
            "response_lengths": gen_len.mean().item(),
        }
        return batch, metrics
