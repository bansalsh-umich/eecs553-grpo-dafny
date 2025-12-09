from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Tuple

from annotation_patch import apply_edits, DafnyAnnotationList, try_parse_edits
from dafny.dafny_file import DafnyFile, Dafny

RL_PROMPT = (
    "An interaction between a user and an expert mathematician / Dafny programmer. "
    "The user provides a Dafny program with no or incomplete annotations that fails to verify. The expert "
    "explains what annotations are missing and provides a JSON \"patch\" to fix the program. "
    "The JSON patch is an array of objects with the following fields:\n"
    f"JSON SCHEMA:\n{json.dumps(DafnyAnnotationList.model_json_schema(), indent=2)}\n"
    "STRICT RULES:\n"
    "* No prose, comments, code fences, or backticks inside <json>...</json> tags.\n"
    "* Each annotation's `content` field is a single Dafny annotation line (no newlines, no indentation).\n"
    "* Use 1-based line numbers and specify the line *before* which the annotation is inserted.\n"
    "* Multiple annotations may share the same line number (apply in listed order).\n\n"
   "The reasoning process and json output are enclosed within <think> </think> and <json> </json> tags, "
    "respectively, i.e., <think> reasoning process here </think> <json> [JSON array ONLY] </json>. The annotations must be "
    "necessary and sufficient to make the program verify. "
    "User:"
    "```"
    "{dafny_body}\n"
    "```"
    "Expert Mathematician/Dafny Programmer: <think>"
)

SFT_SYSTEM_MESSAGE = "You produce verified Dafny programs. Reply with Dafny code only."
SFT_USER_TEMPLATE = (
    "Complete this Dafny implementation so it verifies:\n"
    "{dafny_body}\n"
    "Output only the full Dafny code."
)

FORMAT_WEIGHT = 0.1
COMPILE_WEIGHT = 2.0
VERIFICATION_WEIGHT = 3.0
ASSUMTION_WEIGHT = 1.0
DELETION_WEIGHT = 1.0

RewardFn = Callable[[str, str, Mapping[str, Any], Any], Tuple[float, Dict[str, Any]]]


def get_generated_dafny_code(response: str, original_code: str) -> DafnyFile:
    """
    Interpret model output, accepting either a JSON patch or full Dafny code.

    JSON patches are applied to the original code to reconstruct the annotated
    program locally, keeping generations compact.
    """
    payload = response.strip()
    if not payload:
        raise ValueError("Model response was empty; expected Dafny code or patch.")

    edits = try_parse_edits(payload)
    if edits is not None:
        updated = apply_edits(original_code, edits)
        return DafnyFile.from_code(updated)

    return DafnyFile.from_code(payload)


def format_reward_function(response: str) -> float:
    """
    Reward 1.0 when the output looks like valid Dafny code OR a valid patch.
    """
    stripped = response.strip()
    if not stripped:
        return 0.0
    if try_parse_edits(stripped) is not None:
        return 0.1
    forbidden_markers = ("<think", "<answer", "```")
    return 0.0 if any(marker in stripped for marker in forbidden_markers) else 0.1


def assume_reward_function(original_code: str, modified_code: str) -> float:
    """Reward function for whether no new 'assume' statements were introduced."""
    no_additional_assume = DafnyFile.validate_no_assume(original_code, modified_code)
    if no_additional_assume:
        return 0.2
    return -1.0


def deletion_reward_function(original_code: str, modified_code: str) -> float:
    """Reward function for whether code deletion occurred."""
    no_deletion = DafnyFile.validate_no_deletion(original_code, modified_code)
    if no_deletion:
        return 0.2
    return -1.0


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



@dataclass
class RewardOutput:
    reward: float
    metadata: Dict[str, Any]

RewardFn = Callable[[str, str, Dict[str, Any]], RewardOutput]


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
        original_code = metadata.get("original_code", prompt)
        reward = 0.0
        reward_metadata = {
            "compilation": 0.0,
            "verification": 0.0,
            "format": 0.0,
            "assume": 0.0,
            "deletion": 0.0,
        }

        try:
            dafny_file: DafnyFile = get_generated_dafny_code(response, original_code)
        except ValueError as exc:
            print(f"Error interpreting Dafny output: {exc}")
            # Invalid code → no verification, but return formatting score.
            format_score = format_reward_function(response)
            reward_metadata["format"] = float(format_score)
            reward += format_score
            return RewardOutput(reward=reward, metadata=reward_metadata)

        generated_code = dafny_file.get_code() or ""
        original_code = metadata.get("original_code", prompt)

        # first check if it is formatted
        format_score = format_reward_function(response)
        reward += FORMAT_WEIGHT * format_score
        reward_metadata["format"] = float(format_score)
        if format_score < 0.1:
            return RewardOutput(reward=reward, metadata=reward_metadata)

        assume_score = assume_reward_function(original_code, generated_code)
        reward += ASSUMTION_WEIGHT * assume_score
        reward_metadata["assume"] = float(assume_score)

        deletion_score = deletion_reward_function(original_code, generated_code)
        reward += DELETION_WEIGHT * deletion_score
        reward_metadata["deletion"] = float(deletion_score)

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
