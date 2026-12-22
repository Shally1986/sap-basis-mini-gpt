"""Special tokens and the canonical chat template used for training and inference."""

from __future__ import annotations

PAD_TOKEN = "<|pad|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"

SPECIAL_TOKENS = [PAD_TOKEN, SYSTEM_TOKEN, USER_TOKEN, ASSISTANT_TOKEN, END_TOKEN]
PAD_ID = 0
SYSTEM_ID = 1
USER_ID = 2
ASSISTANT_ID = 3
END_ID = 4

SYSTEM_PROMPT = (
    "You are BasisMini, a small from-scratch SAP Basis study assistant created as a local "
    "proof of concept. Give concise, guide-style troubleshooting guidance. Answers may be "
    "incomplete or wrong; verify against official SAP documentation and SAP Notes."
)


def build_prompt(question: str) -> str:
    """Return the prompt prefix ending with the assistant marker."""
    q = " ".join(str(question).strip().split())
    return (
        f"{SYSTEM_TOKEN}{SYSTEM_PROMPT}{END_TOKEN}"
        f"{USER_TOKEN}{q}{END_TOKEN}"
        f"{ASSISTANT_TOKEN}"
    )


def clean_for_log(text: str, limit: int = 120) -> str:
    """Single-line, length-limited representation for logs."""
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"
