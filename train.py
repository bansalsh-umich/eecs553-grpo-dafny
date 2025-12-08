import html
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import polars as pl
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard.writer import SummaryWriter

from dafny.dafny_file import Dafny
from dafny.dafny_utils import strip_method_and_lemma_bodies
from data_types import Minibatch
from get_data import DEFAULT_SAVE_PATH, load_saved_dafnybench_data
from grpo import rollout, update_policy
from optimizer import MemoryEfficientAdamW
from qwen2_model import Transformer
from tokenizer import Tokenizer
from verification_task import (
    ANNOTATION_PATCH_SCHEMA_JSON,
    RewardFn,
    build_reward_function,
    RL_SYSTEM_MESSAGE,
    RL_USER_TEMPLATE,
)


def _resolve_dataframe(path: Path) -> pl.DataFrame:
    """Return a DafnyBench DataFrame, falling back to the cached parquet."""
    candidate_paths: List[Path] = []
    if path.is_file():
        candidate_paths.append(path)
    elif path.is_dir():
        candidate_paths.append(path / "dafnybench.parquet")
    if DEFAULT_SAVE_PATH not in candidate_paths:
        candidate_paths.append(DEFAULT_SAVE_PATH)

    for candidate in candidate_paths:
        if candidate.exists():
            return load_saved_dafnybench_data(candidate)

    raise FileNotFoundError(
        f"Could not locate DafnyBench parquet at {path} or {DEFAULT_SAVE_PATH}"
    )


def _safe_strip_body(source: Optional[str]) -> Optional[str]:
    if not isinstance(source, str):
        return None
    try:
        return strip_method_and_lemma_bodies(source)
    except ValueError:
        return source


class DafnyBenchDataset(Dataset):
    """Torch dataset that prepares DafnyBench prompts for GRPO training."""

    def __init__(
        self,
        data_path: str,
        tokenizer: Tokenizer,
        split: str = "train",
        test_size: int = 128,
    ):
        super().__init__()
        dataframe = _resolve_dataframe(Path(data_path))
        self.tokenizer = tokenizer
        self.data = self._select_split(dataframe, split, test_size)
        if self.data.height == 0:
            raise ValueError(f"No DafnyBench rows found for split '{split}'.")

    def _select_split(
        self, df: pl.DataFrame, split: str, test_size: int
    ) -> pl.DataFrame:
        total_rows = df.height
        if total_rows == 0 or test_size <= 0:
            return df

        clamped = min(test_size, total_rows)
        if split == "train" and clamped < total_rows:
            return df.slice(0, total_rows - clamped)
        if split == "test":
            return df.slice(total_rows - clamped, clamped)
        return df

    def __len__(self) -> int:
        return self.data.height

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.row(idx, named=True)
        prompt_text, metadata = self._build_prompt(row)
        tokens = self.tokenizer.tokenize(prompt_text)
        return {
            "prompt": prompt_text,
            "prompt_tokens": tokens.tokens,
            "prompt_token_ids": tokens.ids,
            "metadata": metadata,
        }

    def _build_prompt(self, row: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
        snippet, original_code = self._prepare_snippet(row)
        user_prompt = RL_USER_TEMPLATE.format(
            dafny_code_snippet=snippet,
            annotation_schema=ANNOTATION_PATCH_SCHEMA_JSON,
        )
        prompt_text = self.tokenizer.encode_chat(
            [
                {"role": "system", "content": RL_SYSTEM_MESSAGE},
                {"role": "user", "content": user_prompt},
            ]
        )
        metadata = {
            "id": row.get("id"),
            "original_code": original_code or snippet,
        }
        return prompt_text, metadata

    def _prepare_snippet(self, row: Mapping[str, Any]) -> Tuple[str, str]:
        header = row.get("header")
        unannotated_body = row.get("body")
        unimplemented = row.get("unimplemented_body")
        annotated = row.get("annotated_body")

        primary_body = (
            unannotated_body
            or unimplemented
            or _safe_strip_body(annotated)
            or annotated
            or ""
        )
        snippet_parts = [
            part.strip()
            for part in (header, primary_body)
            if isinstance(part, str) and part.strip()
        ]
        if not snippet_parts and isinstance(annotated, str):
            snippet_parts = [annotated.strip()]
        snippet = "\n\n".join(snippet_parts)
        original_code = unannotated_body or snippet
        return snippet, original_code

    @staticmethod
    def collate_fn(
        batch: Sequence[Dict[str, Any]],
    ) -> Tuple[Minibatch, List[Mapping[str, Any]]]:
        minibatch = Minibatch(
            prompts=[item["prompt"] for item in batch],
            prompt_tokens=[item["prompt_tokens"] for item in batch],
            prompt_token_ids=[item["prompt_token_ids"] for item in batch],
        )
        metadata = [item["metadata"] for item in batch]
        return minibatch, metadata


def _sorted_checkpoints(ckpt_dir: Path) -> List[Path]:
    return sorted(ckpt_dir.glob("ckpt_*.pt"))


def _prune_old_checkpoints(ckpt_dir: Path, max_to_keep: Optional[int]) -> None:
    if max_to_keep is None or max_to_keep <= 0:
        return
    ckpt_files = _sorted_checkpoints(ckpt_dir)
    if len(ckpt_files) <= max_to_keep:
        return
    for old_ckpt in ckpt_files[:-max_to_keep]:
        try:
            old_ckpt.unlink()
        except FileNotFoundError:
            # Another process may have already removed it.
            continue


def _save_checkpoint(
    model: Transformer,
    optimizer: MemoryEfficientAdamW,
    step: int,
    ckpt_dir: Path,
    max_to_keep: Optional[int],
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"ckpt_{step:06d}.pt"
    payload: Dict[str, Any] = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, ckpt_path)
    _prune_old_checkpoints(ckpt_dir, max_to_keep)
    return ckpt_path


def _load_checkpoint_if_available(
    ckpt_dir: Path,
    model: Transformer,
    optimizer: MemoryEfficientAdamW,
    resume: bool,
) -> int:
    if not resume:
        return 1
    ckpt_files = _sorted_checkpoints(ckpt_dir)
    if not ckpt_files:
        return 1
    latest_ckpt = ckpt_files[-1]
    checkpoint = torch.load(latest_ckpt, map_location="cpu")
    model_state = checkpoint.get("model_state_dict")
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if model_state is None:
        # Backward compatibility for checkpoints that only stored the model weights.
        model_state = checkpoint
    model.load_state_dict(model_state)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    start_step = int(checkpoint.get("step", 0)) + 1
    print(f"Resumed from {latest_ckpt} (step {start_step - 1})")
    return max(start_step, 1)


def evaluate(
    model: Transformer,
    tokenizer: Tokenizer,
    device: torch.device,
    dtype: torch.dtype,
    config: Mapping[str, Any],
    dataset: DafnyBenchDataset,
    reward_function: RewardFn,
) -> float:
    generator = torch.Generator(device=device)
    batch_size = max(1, config["training"]["batch_size"] // 2)
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        collate_fn=DafnyBenchDataset.collate_fn,
        generator=generator,
        batch_size=batch_size,
        drop_last=False,
    )
    verification_scores: List[float] = []
    for batch, metadata in dataloader:
        responses = rollout(
            model=model,
            tokenizer=tokenizer,
            batch=batch,
            batch_metadata=metadata,
            max_gen_len=config["training"]["max_gen_len"] * 2,
            num_answer_per_question=1,
            reward_function=reward_function,
            device=device,
            dtype=dtype,
        )
        verification_scores.extend(
            response.reward_components.get("verification_reward", 0.0)
            for response in responses
        )
    return float(np.mean(verification_scores)) if verification_scores else 0.0


def main(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    pretrained_model_path = Path(config["model"]["pretrained_model_path"])
    device = torch.device(config["model"]["device"])
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(config["model"]["dtype"], torch.bfloat16)
    torch.set_default_device(device)
    torch.random.manual_seed(config["training"]["random_seed"])
    BATCH_SIZE = config["training"]["batch_size"]
    NUM_QUESTIONS_PER_BATCH = config["training"]["num_questions_per_batch"]
    NUM_ANSWERS_PER_QUESTION = BATCH_SIZE // NUM_QUESTIONS_PER_BATCH

    reward_cfg = config.get("reward", {})
    dafny_binary_path = reward_cfg.get("dafny_binary_path")
    if not dafny_binary_path:
        raise ValueError(
            "Missing 'reward.dafny_binary_path' in config; required for verification."
        )
    reward_function = build_reward_function(dafny_binary_path)

    current_time = datetime.now().strftime(r"%Y%m%d-%H%M%S")
    tb_writer = SummaryWriter(log_dir=f"{config['training']['log_dir']}/{current_time}")
    tokenizer = Tokenizer(str(pretrained_model_path / "tokenizer.json"))

    data_path = config["data"]["path"]
    train_dataset = DafnyBenchDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        split="train",
        test_size=config["data"]["test_size"],
    )
    test_dataset = DafnyBenchDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        split="test",
        test_size=config["data"]["test_size"],
    )
    generator = torch.Generator(device=device)
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=DafnyBenchDataset.collate_fn,
        generator=generator,
        batch_size=NUM_QUESTIONS_PER_BATCH,
        drop_last=False,
    )

    model = Transformer.from_pretrained(pretrained_model_path, device=device).train()

    optimizer = MemoryEfficientAdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        betas=config["training"]["betas"],
        enabled=config["training"]["memory_efficient_adamw"],
    )

    max_checkpoints_to_keep = config["training"].get("max_checkpoints_to_keep")
    resume_from_latest = config["training"].get("resume_from_latest", True)
    ckpt_dir = Path(config["training"]["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_step = _load_checkpoint_if_available(
        ckpt_dir=ckpt_dir,
        model=model,
        optimizer=optimizer,
        resume=resume_from_latest,
    )
    start_time = time.time()

    for step, (batch, metadata) in enumerate(train_dataloader, start=start_step):
        print(f"\rStep {step}", flush=True, end="")
        responses = rollout(
            model=model,
            tokenizer=tokenizer,
            batch=batch,
            batch_metadata=metadata,
            max_gen_len=config["training"]["max_gen_len"],
            num_answer_per_question=NUM_ANSWERS_PER_QUESTION,
            reward_function=reward_function,
            device=device,
            dtype=dtype,
        )
        if config["training"]["skip_unfinished_episodes"]:
            responses = [response for response in responses if response.is_complete]
        if not responses:
            continue
        results = update_policy(
            model=model,
            optimizer=optimizer,
            responses=responses,
            micro_batch_size=config["training"]["micro_batch_size"],
            pad_token_id=tokenizer.pad_token_id,
            max_grad_norm=config["training"]["max_grad_norm"],
            device=device,
            dtype=dtype,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        end_time = time.time()
        duration = end_time - start_time
        start_time = end_time

        rewards = [response.reward for response in responses]
        format_scores = [
            response.reward_components.get("format_reward", 0.0)
            for response in responses
        ]
        verification_scores = [
            response.reward_components.get("verification_reward", 0.0)
            for response in responses
        ]
        assumption_scores = [
            response.reward_components.get("assumption_reward", 0.0)
            for response in responses
        ]
        deletion_scores = [
            response.reward_components.get("deletion_reward", 0.0)
            for response in responses
        ]
        num_finished = sum(response.is_complete for response in responses)
        mean_reward = float(np.mean(rewards))
        std_reward = float(np.std(rewards))
        verification_rate = float(np.mean(verification_scores))
        format_reward = float(np.mean(format_scores))
        assumption_reward = float(np.mean(assumption_scores))
        deletion_reward = float(np.mean(deletion_scores))
        grad_norm = results["grad_norm"]
        entropy = results["entropy"]
        lr = optimizer.param_groups[0]["lr"]
        loss = results["loss"]
        mean_response_len = np.mean(
            [len(response.generated_token_ids) for response in responses]
        )
        print(
            f"\rStep {step}, mean_reward: {mean_reward:.2f}, "
            f"verification_rate: {verification_rate:.2f}, "
            f"grad_norm: {grad_norm:.2f}, duration: {duration:.2f}, "
            f"num_finished_responses: {num_finished}, "
            f"mean_response_len: {mean_response_len:.2f}, "
            f"entropy: {entropy:.2f}"
        )
        if step % config["training"]["eval_interval"] == 0:
            eval_success_rate = evaluate(
                model=model,
                tokenizer=tokenizer,
                device=device,
                dtype=dtype,
                config=config,
                dataset=test_dataset,
                reward_function=reward_function,
            )
            print(f"\rEval verification rate: {eval_success_rate:.2f}" + " " * 100)
            tb_writer.add_scalar("success_rate/eval", eval_success_rate, step)

        tb_writer.add_scalar("loss", loss, step)
        tb_writer.add_scalar("mean_reward", mean_reward, step)
        tb_writer.add_scalar("std_reward", std_reward, step)
        tb_writer.add_scalar("success_rate/train", verification_rate, step)
        tb_writer.add_scalar("format_reward", format_reward, step)
        tb_writer.add_scalar("assumption_reward", assumption_reward, step)
        tb_writer.add_scalar("deletion_reward", deletion_reward, step)
        tb_writer.add_scalar("grad_norm", grad_norm, step)
        tb_writer.add_scalar("duration", duration, step)
        tb_writer.add_scalar("num_finished_responses", num_finished, step)
        tb_writer.add_scalar("learning_rate", lr, step)
        tb_writer.add_scalar("mean_response_len", mean_response_len, step)
        tb_writer.add_scalar("entropy", entropy, step)
        for i, response in enumerate(responses):
            text = html.escape(response.full_text)
            tb_writer.add_text(f"text_{i}", f"<pre>{text}</pre>", step)

        if step % config["training"]["ckpt_save_interval"] == 0:
            output_file = _save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step,
                ckpt_dir=ckpt_dir,
                max_to_keep=max_checkpoints_to_keep,
                extra={"config": config},
            )
            print(f"Saved checkpoint to {output_file}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.config)
