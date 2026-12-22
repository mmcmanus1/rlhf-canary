"""Check that the runner only passes arguments the installed TRL accepts."""

import ast
import inspect
from pathlib import Path

import pytest

import canary.runner.local as local

trl = pytest.importorskip("trl")
CALLS = [
    node
    for node in ast.walk(ast.parse(Path(local.__file__).read_text()))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
]


@pytest.mark.parametrize(
    "name", ["SFTConfig", "SFTTrainer", "DPOConfig", "DPOTrainer", "PPOConfig", "PPOTrainer"]
)
def test_runner_arguments_match_trl(name):
    calls = [c for c in CALLS if c.func.id == name]
    assert calls, f"{name} is not used by the runner"
    accepted = inspect.signature(getattr(trl, name).__init__).parameters
    passed = {k.arg for c in calls for k in c.keywords if k.arg}
    assert not passed - set(accepted)
