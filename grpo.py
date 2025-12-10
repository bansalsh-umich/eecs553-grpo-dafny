import dataclasses
import gc
import math
from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence, Tuple, Dict, List

import numpy as np
import torch

from data_types import Response, Minibatch
from qwen2_model import Transformer
from tokenizer import Tokenizer

from verification_task import RewardFn, RewardOutput


# def _coerce_reward_output(
#     reward_output: Any,
# ) -> Tuple[float, Dict[str, Any]]:
#     """Normalize reward function outputs into (reward, info) form.

#     TODO: make this function unnecessary by fixing reward_function return type
#     """
#     reward_value: float
#     reward_info: Dict[str, Any]
#     if isinstance(reward_output, tuple) and len(reward_output) == 2:
#         reward_value = float(reward_output[0])
#         reward_info = dict(reward_output[1] or {})
#     elif isinstance(reward_output, dict):
#         reward_value = float(reward_output.get("reward", 0.0))
#         reward_info = dict(reward_output.get("reward_info", {}))
#         # If reward_info empty but dict contains raw metrics, reuse them.
#         if not reward_info:
#             reward_info = {
#                 k: v
#                 for k, v in reward_output.items()
#                 if k not in {"reward", "reward_info"}
#             }
#     else:
#         raise TypeError(
#             "Reward function must return either (value, info) tuple or "
#             "a dict containing 'reward'/'reward_info' keys."
#         )

#     # Ensure expected component names are always populated for logging.
#     if "verification_reward" not in reward_info:
#         reward_info["verification_reward"] = reward_info.get("verification", 0.0)
#     if "format_reward" not in reward_info:
#         reward_info["format_reward"] = reward_info.get("format", 0.0)
#     if "assumption_reward" not in reward_info:
#         reward_info["assumption_reward"] = reward_info.get("assume", 0.0)
#     if "deletion_reward" not in reward_info:
#         reward_info["deletion_reward"] = reward_info.get("deletion", 0.0)
#     if "compilation_reward" not in reward_info and "compilation" in reward_info:
#         reward_info["compilation_reward"] = reward_info.get("compilation", 0.0)
#     return reward_value, reward_info


@torch.no_grad()
def rollout(
    model: Transformer,
    batch: Minibatch,
    batch_metadata: Sequence[Mapping[str, Any]],
    tokenizer: Tokenizer,
    max_gen_len: int,
    num_answer_per_question: int,
    reward_function: RewardFn,
    device: torch.device,
    dtype: torch.dtype,
    end_text: Optional[str] = None,
) -> List[Response]:
    end_token = tokenizer.eos_token
    end_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    prompt_token_ids = batch.prompt_token_ids
    bsz = len(batch.prompts) * num_answer_per_question
    min_prompt_len = min(len(t) for t in prompt_token_ids)
    max_prompt_len = max(len(t) for t in prompt_token_ids)
    total_len = max_gen_len + max_prompt_len
    model.init_kv_cache(
        max_batch_size=bsz,
        max_seq_len=total_len,
        device=device,
        dtype=dtype,
    )
    tokens = torch.full((bsz, total_len), pad_token_id, dtype=torch.long, device=device)
    for k, t in enumerate(prompt_token_ids):
        offset = k * num_answer_per_question
        for i in range(num_answer_per_question):
            tokens[offset + i, : len(t)] = torch.tensor(
                t, dtype=torch.long, device=device
            )

    prev_pos = 0
    input_text_mask = tokens != pad_token_id
    assert min_prompt_len < total_len
    is_finished = torch.zeros((bsz,), dtype=torch.bool, device=device)

    for cur_pos in range(min_prompt_len, total_len):
        print(
            f"\r* Generating trajectories: {cur_pos - min_prompt_len:>4d}/{total_len - min_prompt_len:>4d}",
            flush=True,
            end="",
        )
        with torch.autocast(device_type=device.type, dtype=dtype):
            logits = model.inference(tokens[:, prev_pos:cur_pos], prev_pos)
        probs = torch.softmax(logits[:, -1], dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        next_token = next_token.reshape(-1)
        next_token = torch.where(
            input_text_mask[:, cur_pos], tokens[:, cur_pos], next_token
        )
        # if an rollout is finished, we fill the rest of the tokens with pad_token_id
        next_token = torch.where(is_finished, pad_token_id, next_token)
        tokens[:, cur_pos] = next_token
        if end_token_id is not None:
            is_end_token = next_token == end_token_id
            is_generated_token = ~input_text_mask[:, cur_pos]
            is_finished = is_finished | (is_end_token & is_generated_token)
        prev_pos = cur_pos
        if is_finished.all():
            break
    model.del_kv_cache()
    gc.collect()
    torch.cuda.empty_cache()

    is_finished_list = is_finished.tolist()
    tokens_list = tokens.tolist()

    # prepare the output responses
    responses: List[Response] = []
    for i in range(bsz // num_answer_per_question):
        for j in range(num_answer_per_question):
            idx = i * num_answer_per_question + j
            generated_token_ids = tokens_list[idx][len(batch.prompt_token_ids[i]) :]
            # remove padding tokens
            if pad_token_id in generated_token_ids:
                generated_token_ids = generated_token_ids[
                    : generated_token_ids.index(pad_token_id)
                ]
            generated_text = tokenizer.detokenize(generated_token_ids)

            if end_text is not None and end_text in generated_text:
                generated_text = generated_text.split(end_text)[0] + end_text

            reward_output: RewardOutput = reward_function(
                prompt=batch.prompts[i],
                response=generated_text,
                metadata=batch_metadata[i],
                end_token=end_token,
            )
            response = Response(
                prompt=batch.prompts[i],
                full_text=batch.prompts[i] + generated_text,
                completion_text=generated_text,
                prompt_token_ids=batch.prompt_token_ids[i],
                prompt_tokens=batch.prompt_tokens[i],
                generated_token_ids=generated_token_ids,
                is_complete=is_finished_list[idx],
                reward=reward_output.reward,
                reward_components=reward_output.metadata,
            )
            responses.append(response)
    # clear the output line
    print("\r", end=" " * 100, flush=True)
    return responses


def normalize_rewards_per_group(responses: List[Response]) -> List[Response]:
    """Normalize rewards per group. A group is defined by the prompt."""
    groups = defaultdict(list)
    for response in responses:
        groups[response.prompt].append(response)
    output = []
    for group in groups.values():
        group_rewards = [item.reward for item in group]
        mean_reward = np.mean(group_rewards)
        std_reward = np.std(group_rewards)
        for response in group:
            normalized_reward = (response.reward - mean_reward) / (std_reward + 1e-4)
            response = dataclasses.replace(response, reward=normalized_reward)
            output.append(response)
    return output


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.nn.functional.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
    return entropy


def update_policy(
    model,
    optimizer,
    responses: List[Response],
    micro_batch_size: int,
    pad_token_id: int,
    max_grad_norm: float,
    device: torch.device,
    dtype: torch.dtype,
):
    """Update the policy using the GRPO algorithm."""
    responses = normalize_rewards_per_group(responses)
    # sort responses by token length for efficient (micro-)batching
    responses.sort(key=lambda x: len(x.prompt_token_ids) + len(x.generated_token_ids))
    num_micro_batches = math.ceil(len(responses) / micro_batch_size)
    num_target_tokens = sum(len(response.generated_token_ids) for response in responses)
    entropy = 0.0

    for i in range(0, len(responses), micro_batch_size):
        print(
            f"\r* Computing policy gradient: {i:>2d}/{len(responses):>2d}",
            flush=True,
            end="",
        )
        j = min(i + micro_batch_size, len(responses))
        batch_responses = responses[i:j]
        batch_lengths = [
            len(response.prompt_token_ids) + len(response.generated_token_ids)
            for response in batch_responses
        ]
        batch_max_length = max(batch_lengths)
        batch_token_ids = [
            response.prompt_token_ids
            + response.generated_token_ids
            + [pad_token_id] * (batch_max_length - batch_lengths[i])
            for i, response in enumerate(batch_responses)
        ]
        batch_masks = [
            [0] * len(response.prompt_token_ids)
            + [1] * len(response.generated_token_ids)
            + [0] * (batch_max_length - batch_lengths[i])
            for i, response in enumerate(batch_responses)
        ]
        batch_advantages = [response.reward for response in batch_responses]
        batch_token_ids = torch.tensor(batch_token_ids, device=device, dtype=torch.long)
        batch_masks = torch.tensor(batch_masks, device=device, dtype=torch.bool)
        batch_advantages = torch.tensor(
            batch_advantages, device=device, dtype=torch.float32
        )

        with torch.autocast(device_type=device.type, dtype=dtype):
            input_token_ids = batch_token_ids[:, :-1]
            target_token_ids = batch_token_ids[:, 1:]
            target_masks = batch_masks[:, 1:]
            logits = model.forward(input_token_ids).float()

        log_probs = -torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_token_ids.reshape(-1),
            ignore_index=pad_token_id,
            reduction="none",
        ).reshape(input_token_ids.shape[0], -1)

        with torch.no_grad():
            token_entropy = compute_entropy(logits)
            entropy = entropy + (token_entropy * target_masks).sum() / num_target_tokens

        obj = log_probs * batch_advantages[:, None]
        # per-token objective
        obj = (obj * target_masks).sum() / num_target_tokens
        loss = -obj
        loss.backward()

    # update the policy
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=max_grad_norm
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": loss.item(),
        "grad_norm": grad_norm.item(),
        "entropy": entropy.item(),
    }
