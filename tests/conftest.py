"""Shared fixtures: a small source tree that exercises the analyser."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SAMPLE = r"""
X: int = 1
Y = 2


def helper(a):
    return a


class C:
    kind = "plain"
    typed: int = 3

    def __init__(self):
        self.size = 0

    def open(self, path, *, mode="r", **kw):
        a, b = 1, 2
        total = 0
        total += a
        for item in [a, b]:
            pass
        with helper(path) as handle:
            pass
        f = open(path)
        return '\n'.join([path, ''])

    def run(self):
        return self.open("x")


class Outer:
    class Inner:
        def a(self):
            return self.b()

        def b(self):
            return helper(1)


def merge(a, b, /, c, *rest, key=None, **extra):
    d = {**a, **b}
    return helper(d)


if __name__ == "__main__":
    merge({}, {}, 1)
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A directory `proj/` holding one module, `mod.py`."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "mod.py").write_text(SAMPLE, encoding="utf-8")
    return root


@pytest.fixture
def questions_path() -> str:
    return str(Path(__file__).resolve().parent.parent / "py2dataset_questions.json")


class FakeLLM:
    """Stands in for llama_cpp.Llama: one token per whitespace-separated word."""

    def __init__(self, reply: str = "documentation") -> None:
        self.reply = reply
        self.prompts = []

    def tokenize(self, data: bytes):
        return data.split()

    def __call__(self, prompt: str, **params):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"choices": [{"text": self.reply}]}

    def create_chat_completion(self, messages, **params):
        self.prompts.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"choices": [{"message": {"content": self.reply}}]}


def make_model_config(llm, n_ctx: int = 0, max_tokens: int = 0) -> dict:
    """A model_config dict shaped like get_model's result, around a fake model."""
    config = {
        "system_prompt": "Document this module:\n{context}\n",
        "instruction_prompt": "Objects:\n{code_objects}\nInstruction:\n{query}\n",
        "prompt_template": "SYSTEM: {system_prompt} USER: {instruction_prompt} ASSISTANT:",
    }
    config["inference_model"] = {
        "model_params": {"n_ctx": n_ctx} if n_ctx else {},
        "generation_params": {"max_tokens": max_tokens} if max_tokens else {},
    }
    config["model"] = llm
    return config
