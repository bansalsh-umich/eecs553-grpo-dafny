import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Tuple

from annotation_patch import apply_edits, patch_json_schema, try_parse_edits
from dafny.dafny_file import DafnyFile, Dafny

ANNOTATION_PATCH_SCHEMA = patch_json_schema()
ANNOTATION_PATCH_SCHEMA_JSON = json.dumps(ANNOTATION_PATCH_SCHEMA, indent=2)

RL_SYSTEM_MESSAGE = (
    "You revise Dafny programs by ADDING ONLY annotations (ghost code, specs, invariants). "
    "Respond ONLY with JSON matching the provided schema."
)
RL_USER_TEMPLATE = (
    "Add the minimal Dafny annotations needed for verification.\n"
    "Return ONLY a JSON array that matches this schema:\n"
    "{annotation_schema}\n\n"
    "IMPORTANT:\n"
    "- Use 1-based line numbers from the ORIGINAL code.\n"
    "- Only insert; do NOT delete or rewrite existing lines.\n"
    "- `position` must be `insert_before` or `insert_after` relative to the anchor line.\n"
    "- Keep indentation consistent; set `indent` false only if you supply your own whitespace.\n"
    "- No prose, no code fences, no explanations outside the JSON.\n\n"
    "PROGRAM:\n"
    "{dafny_code_snippet}\n"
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


RewardFn = Callable[[str, str, Dict[str, Any]], Tuple[float, Dict[str, Any]]]


def build_reward_function(dafny_binary: Path) -> RewardFn:
    """
    Build a reward function that scores generations using Dafny verification
    along with auxiliary shaping terms defined in verification_task.
    """

    dafny = Dafny(dafny_binary)

    def reward_fn(
        prompt: str, response: str, metadata: Dict[str, Any], end_token: int = 0
    ) -> Tuple[float, Dict[str, Any]]:
        # TODO: Clean this up, use end token correctly
        original_code = metadata.get("original_code", prompt)
        # print("completion: ", completion)
        # print("original_code: ", original_code)
        try:
            dafny_file: DafnyFile = get_generated_dafny_code(response, original_code)
        except ValueError as exc:
            print(f"Error interpreting Dafny output: {exc}")
            # Invalid code → no verification, but return formatting score.
            format_score = format_reward_function(response)
            components = {
                "compilation": 0.0,
                "verification": 0.0,
                "format": float(format_score),
                "assume": 0.0,
                "deletion": 0.0,
            }
            return 0.0, components

        generated_code = dafny_file.get_code() or ""
        original_code = metadata.get("original_code", prompt)

        # first check if it is formatted
        format_score = format_reward_function(response)
        if format_score < 0.1:
            components = {
                "compilation": 0.0,
                "verification": 0.0,
                "format": float(format_score),
                "assume": 0.0,
                "deletion": 0.0,
            }
            return 0.0, components

        assume_score = assume_reward_function(original_code, generated_code)
        print(f"Assume score: {assume_score}")

        deletion_score = deletion_reward_function(original_code, generated_code)
        print(f"Deletion score: {deletion_score}")

        compile_score = compile_reward_function(dafny_file, dafny)
        print(f"Compile score: {compile_score}")
        if compile_score < 1.0:
            components: Dict[str, Any] = {
                "compilation": float(compile_score),
                "verification": 0.0,
                "format": float(format_score),
                "assume": float(assume_score),
                "deletion": float(deletion_score),
            }

        verification_score = verification_reward_function(dafny_file, dafny)
        print(f"Verification score: {verification_score}")
        # format_score = format_reward_function(completion)
        # print(f"Format score: {format_score}")
        components: Dict[str, Any] = {
            "compilation": float(compile_score),
            "verification": float(verification_score),
            "format": float(format_score),
            "assume": float(assume_score),
            "deletion": float(deletion_score),
        }

        # Main scalar reward is verification; other components are logged for analysis.
        return (
            FORMAT_WEIGHT * format_score
            + COMPILE_WEIGHT * compile_score
            + VERIFICATION_WEIGHT * verification_score
            + ASSUMTION_WEIGHT * assume_score
            + DELETION_WEIGHT * deletion_score,
            components,
        )

    return reward_fn
