from dataclasses import dataclass
import html
import logging
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import gc
import os
import numpy as np

import polars as pl
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard.writer import SummaryWriter

from dafny.dafny_utils import strip_method_and_lemma_bodies
from data_types import Minibatch
from get_data import (
    DEFAULT_SAVE_PATH,
    load_saved_dafnybench_data,
    load_dafnybench_data,
    save_dafnybench_data,
)
from grpo import rollout, update_policy
from optimizer import MemoryEfficientAdamW
from qwen2_model import Transformer
from tokenizer import Tokenizer
from verification_task import (
    RewardFn,
    build_reward_function,
    RL_SYSTEM_PROMPT,
    RL_USER_PROMPT,
)
from enum import Enum


# Set CUDA memory allocation config to reduce fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _setup_logging(log_dir: str = "log") -> logging.Logger:
    """Set up logging to a new numbered log file."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Find the next available log number
    existing_logs = list(log_path.glob("training_*.log"))
    if existing_logs:
        numbers = []
        for log_file in existing_logs:
            try:
                num = int(log_file.stem.split("_")[1])
                numbers.append(num)
            except (IndexError, ValueError):
                continue
        next_num = max(numbers) + 1 if numbers else 0
    else:
        next_num = 0

    log_file = log_path / f"training_{next_num}.log"

    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    logger.addHandler(file_handler)

    print(f"Logging to {log_file}")
    return logger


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

    # try to download the data
    try:
        data = load_dafnybench_data()
        save_dafnybench_data(data, path)
        return data
    except Exception:
        pass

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


class DafnyAnnotatorDataset(Dataset):
    """Torch dataset that prepares DafnyBench prompts for GRPO training."""

    class Split(Enum):
        TRAIN = "train"
        TEST = "test"

    def __init__(
        self,
        data_path: str,
        tokenizer: Tokenizer,
        split: Split,
        test_size: int = 128,
    ):
        super().__init__()
        dataframe = _resolve_dataframe(Path(data_path))
        self.tokenizer = tokenizer
        self.data = self._select_split(dataframe, split, test_size)
        if self.data.height == 0:
            raise ValueError(f"No DafnyBench rows found for split '{split}'.")

    def _select_split(
        self, df: pl.DataFrame, split: Split, test_size: int
    ) -> pl.DataFrame:
        """Select train or test split from the DataFrame."""
        total_rows = df.height
        if total_rows == 0 or test_size <= 0:
            return df

        clamped = min(test_size, total_rows)
        if split == DafnyAnnotatorDataset.Split.TRAIN and clamped < total_rows:
            return df.slice(0, total_rows - clamped)
        if split == DafnyAnnotatorDataset.Split.TEST:
            return df.slice(total_rows - clamped, clamped)
        return df

    def __len__(self) -> int:
        return self.data.height

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.row(idx, named=True)
        prompt_components = self._build_prompt(row)
        tokens = self.tokenizer.tokenize(prompt_components.prompt_text)
        return {
            "prompt": prompt_components.prompt_text,
            "prompt_tokens": tokens.tokens,
            "prompt_token_ids": tokens.ids,
            "metadata": prompt_components.metadata,
        }

    @dataclass
    class PromptComponents:
        prompt_text: str
        metadata: Dict[str, Any]

    def _build_prompt(self, row: Dict[str, Any]) -> PromptComponents:
        code = row.get("body") or ""
        unimplemented = row.get("unimplemented_body") or ""
        metadata: Dict[str, Any] = {
            "id": row.get("id"),
            "body": code,
            "unimplemented_body": unimplemented,
        }
        prompt = RL_SYSTEM_PROMPT + RL_USER_PROMPT.format(dafny_body=code)
        return DafnyAnnotatorDataset.PromptComponents(
            prompt_text=prompt,
            metadata=metadata,
        )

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
    try:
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
    except Exception as exc:
        print(f"Failed to load checkpoint from {ckpt_dir}: {exc}")
        return 1


def evaluate(
    model: Transformer,
    tokenizer: Tokenizer,
    device: torch.device,
    dtype: torch.dtype,
    config: Mapping[str, Any],
    dataset: DafnyAnnotatorDataset,
    reward_function: RewardFn,
) -> float:
    generator = torch.Generator(device=device)
    batch_size = max(1, config["training"]["batch_size"] // 2)
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        collate_fn=DafnyAnnotatorDataset.collate_fn,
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
            response.reward_components.get("verification", 0.0)
            for response in responses
        )
    return float(np.mean(verification_scores)) if verification_scores else 0.0


def main(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger = _setup_logging()
    logger.info(f"Config: {config_path}")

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
    train_dataset = DafnyAnnotatorDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        split="train",
        test_size=config["data"]["test_size"],
    )
    test_dataset = DafnyAnnotatorDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        split="test",
        test_size=config["data"]["test_size"],
    )
    generator = torch.Generator(device=device)
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=DafnyAnnotatorDataset.collate_fn,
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

    DEFAULT_NUM_EPOCHS = 8
    if "num_epochs" in config["training"]:
        num_epochs = config["training"]["num_epochs"]
    else:
        num_epochs = DEFAULT_NUM_EPOCHS
        print(
            f"'num_epochs' not specified in config; defaulting to {DEFAULT_NUM_EPOCHS} epochs."
        )

    for epoch in range(num_epochs):
        print(f"Starting epoch {epoch + 1}/{num_epochs}")
        start_step = start_step if epoch == 0 else 1
        for step, (batch, metadata) in enumerate(train_dataloader, start=start_step):
            step = epoch * len(train_dataloader) + step
            print(f"\rStep {step}", flush=True, end="")
            try:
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
                    end_text="</json>",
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
            except torch.cuda.OutOfMemoryError:
                skipped_ids = [m.get("id", "unknown") for m in metadata]
                oom_msg = f"CUDA OOM at step {step}, skipping batch. Skipped sample IDs: {skipped_ids}"
                print(f"\n{oom_msg}")
                logger.warning(oom_msg)
                gc.collect()
                torch.cuda.empty_cache()
                optimizer.zero_grad(set_to_none=True)
                continue
            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.time()
            duration = end_time - start_time
            start_time = end_time

            rewards = [response.reward for response in responses]
            format_scores = [
                response.reward_components.get("format", 0.0) for response in responses
            ]
            verification_scores = [
                response.reward_components.get("verification", 0.0)
                for response in responses
            ]
            assumption_scores = [
                response.reward_components.get("assumption", 0.0) for response in responses
            ]
            deletion_scores = [
                response.reward_components.get("deletion", 0.0) for response in responses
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
            step_msg = (
                f"step={step}, mean_reward={mean_reward:.4f}, std_reward={std_reward:.4f}, "
                f"verification_rate={verification_rate:.4f}, format_reward={format_reward:.4f}, "
                f"assumption_reward={assumption_reward:.4f}, deletion_reward={deletion_reward:.4f}, "
                f"loss={loss:.4f}, grad_norm={grad_norm:.4f}, entropy={entropy:.4f}, "
                f"lr={lr:.6f}, duration={duration:.2f}, "
                f"num_finished={num_finished}, mean_response_len={mean_response_len:.2f}"
            )
            print(step_msg)
            logger.info(step_msg)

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
                logger.info(f"checkpoint_saved={output_file}, step={step}")

            if step % config["training"]["eval_interval"] == 0:
                print("Evaluation Interval is Ignored: We evaluate once per epoch.")
                # eval_success_rate = evaluate(
                #     model=model,
                #     tokenizer=tokenizer,
                #     device=device,
                #     dtype=dtype,
                #     config=config,
                #     dataset=test_dataset,
                #     reward_function=reward_function,
                # )
                # print(f"\rEval verification rate: {eval_success_rate:.2f}" + " " * 100)
                # logger.info(
                #     f"eval, step={step}, eval_verification_rate={eval_success_rate:.4f}"
                # )
                # tb_writer.add_scalar("success_rate/eval", eval_success_rate, step)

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

            gc.collect()
            torch.cuda.empty_cache()
        step = (epoch + 1) * len(train_dataloader)
        output_file = _save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=step,
            ckpt_dir=ckpt_dir,
            max_to_keep=max_checkpoints_to_keep,
            extra={"config": config},
        )
        print(f"Saved checkpoint to {output_file}")
        logger.info(f"checkpoint_saved={output_file}, step={step}")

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
        logger.info(
            f"eval, step={step}, eval_verification_rate={eval_success_rate:.4f}"
        )
        tb_writer.add_scalar("success_rate/eval", eval_success_rate, step)
        


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.config)
