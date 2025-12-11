from dataclasses import dataclass
import json
import re

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

from annotation_patch import (
    DafnyAnnotation,
    apply_edits,
    DafnyAnnotationList,
)
from dafny.dafny_file import DafnyFile, Dafny
import re

RL_SYSTEM_PROMPT = (
    "An interaction between a user and an expert mathematician / Dafny programmer. "
    "The user provides a Dafny program with no or incomplete annotations that fails to verify. The expert "
    'explains what annotations are missing and provides a JSON "patch" to fix the program. '
    "The JSON patch is an array of objects with the following fields:\n"
    f"JSON SCHEMA:\n{json.dumps(DafnyAnnotationList.model_json_schema(), indent=2)}\n"
    "STRICT RULES:\n"
    "* No prose, comments, code fences, or backticks inside <json>...</json> tags.\n"
    "* Each annotation's `content` field is a single Dafny annotation line (no newlines, no indentation).\n"
    "* Use 1-based line numbers and specify the line *before* which the annotation is inserted.\n"
    "* Multiple annotations may share the same line number (apply in listed order).\n\n"
    "The reasoning process and json output are enclosed within <think> </think> and <json> </json> tags, "
    "respectively, i.e., <think> reasoning process here </think> <json> [JSON array ONLY] </json>. The annotations must be "
    "necessary and sufficient to make the program verify. After you close the </json> tag, the end token follows immediately.\n\n"
)
RL_USER_PROMPT = (
    "User:\n```\n{dafny_body}\n```\nExpert Mathematician/Dafny Programmer: <think>"
)

SFT_SYSTEM_MESSAGE = "You produce verified Dafny programs. Reply with Dafny code only."
SFT_USER_TEMPLATE = (
    "Complete this Dafny implementation so it verifies:\n"
    "{dafny_body}\n"
    "Output only the full Dafny code."
)

FORMAT_WEIGHT = 0.3
COMPILE_WEIGHT = 1.0
VERIFICATION_WEIGHT = 3.0
ASSUMTION_WEIGHT = 1.0


@dataclass
class RewardOutput:
    reward: float
    metadata: Dict[str, Any]


RewardFn = Callable[[str, str, Dict[str, Any]], RewardOutput]


def extract_json_patch(response: str) -> str:
    """
    Extract the JSON patch from model output enclosed in <json>...</json> tags.
    Raises ValueError if tags are missing or malformed.
    """
    match = re.search(r"<json>\s*(.*?)\s*</json>", response, re.DOTALL)
    if not match:
        raise ValueError(
            "Missing or malformed <json>...</json> tags in model response."
        )
    return match.group(1).strip()


def verify_json_patch_format(patch_str: str) -> DafnyAnnotationList:
    """
    Verify that the provided string is a valid JSON array of DafnyAnnotation objects.
    Raises ValueError if the format is invalid.
    """
    try:
        patch = DafnyAnnotationList.model_validate_json(patch_str)
        return patch
    except Exception as exc:
        raise ValueError(f"Invalid JSON patch format: {exc}") from exc


def get_generated_dafny_code(
    original_code: str, patch: Sequence[DafnyAnnotation]
) -> DafnyFile:
    """
    Apply the annotation patch to the original Dafny code to produce the modified code.
    Raises ValueError if the patch cannot be applied.
    """

    updated = apply_edits(original_code, patch)
    return DafnyFile.from_code(updated)


def assume_reward_function(json_path: Sequence[DafnyAnnotation]) -> float:
    """Reward function for whether no new 'assume' statements were introduced."""
    # if it starts with assume, return -1.0
    for annotation in json_path:
        if annotation.content.strip().startswith("assume"):
            return -1.0
    return 0.0


def compile_reward_function(dafny_file: DafnyFile, dafny: Dafny) -> float:
    """Reward function for whether the modified Dafny code compiles."""
    compiles = dafny.compile_no_verify(dafny_file)
    if compiles:
        return 1.0
    return 0.0


def verification_reward_function(dafny_file: DafnyFile, dafny: Dafny) -> float:
    """Reward function for whether the modified Dafny code verifies."""
    verifies = dafny.verify(dafny_file)
    if verifies:
        return 1.0
    return 0.0


def build_reward_function(dafny_binary: Path) -> RewardFn:
    """
    Build a reward function that scores generations using Dafny verification
    along with auxiliary shaping terms defined in verification_task.
    """

    dafny = Dafny(dafny_binary)

    def reward_fn(
        prompt: str, response: str, metadata: Dict[str, Any], end_token: int = 0
    ) -> RewardOutput:
        # TODO: Clean this up, use end token correctly
        unannotated_code: str = metadata.get("body") # type: ignore
        reward = 0.0
        reward_metadata = {
            "format": 0.0,
            "assume": 0.0,
            "compilation": 0.0,
            "verification": 0.0,
        }

        # 1. extract the json array from response (within <json>...</json> tags)
        # 2. Verify the format of the json. If invalid, return 0 reward.
        # 3. Apply the patch to the unannotated code to get the generated code
        # 4. Run the reward functions on the generated code

        try:
            json_patch_str: str = extract_json_patch(response)
        except ValueError:
            # print(f"Missing or malformed <json> tags. {response}")
            return RewardOutput(reward=reward, metadata=reward_metadata)

        try:
            json_patch = verify_json_patch_format(json_patch_str)
        except ValueError:
            # print(f"Invalid JSON patch format. {json_patch_str}")
            return RewardOutput(reward=reward, metadata=reward_metadata)
        reward += FORMAT_WEIGHT
        reward_metadata["format"] = FORMAT_WEIGHT

        try:
            dafny_file: DafnyFile = get_generated_dafny_code(
                unannotated_code, json_patch.root
            )
        except ValueError as exc:
            print(f"Error interpreting Dafny output: {exc}")
            # Invalid code → no verification, but return formatting score.
            return RewardOutput(reward=reward, metadata=reward_metadata)

        generated_code = dafny_file.get_code()
        if generated_code is None:
            print("Generated DafnyFile has no code.")
            return RewardOutput(reward=reward, metadata=reward_metadata)
        

        assume_score = assume_reward_function(json_patch.root)
        reward += ASSUMTION_WEIGHT * assume_score
        reward_metadata["assume"] = float(assume_score)
        if assume_score < 0.0:
            return RewardOutput(reward=reward, metadata=reward_metadata)

        compile_score = compile_reward_function(dafny_file, dafny)
        reward += COMPILE_WEIGHT * compile_score
        reward_metadata["compilation"] = float(compile_score)
        if compile_score < 1.0:
            return RewardOutput(reward=reward, metadata=reward_metadata)

        verification_score = verification_reward_function(dafny_file, dafny)
        reward += VERIFICATION_WEIGHT * verification_score
        reward_metadata["verification"] = float(verification_score)
        return RewardOutput(reward=reward, metadata=reward_metadata)

    return reward_fn
