"""
Tests for dispatching to an integration entrypoint selected with ``trainer.override_entrypoint``.

Run with:
uv run --isolated --extra skyrl-train --extra dev pytest tests/train/test_override_entrypoint.py
"""

import sys
import types

import pytest

from examples.train.algorithms.dapo import main_dapo
from skyrl.train.entrypoints import main_base

INTEGRATION = "tests_override_entrypoint_integration"


@pytest.fixture
def integration(monkeypatch):
    """An importable integration module whose ``main`` records the recipe it was handed."""
    calls = []
    module = types.ModuleType(INTEGRATION)
    module.main = lambda **recipe: calls.append(recipe)
    monkeypatch.setitem(sys.modules, INTEGRATION, module)
    return calls


def test_no_override_entrypoint_is_not_dispatched(integration):
    assert main_base.run_override_entrypoint(["trainer.strategy=megatron"]) is False
    assert integration == []


def test_main_base_dispatches_without_a_recipe(integration, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main_base", f"trainer.override_entrypoint={INTEGRATION}", "trainer.epochs=1"])
    main_base.main()
    assert integration == [{}]


def test_dapo_dispatches_with_its_config_and_trainer(integration, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main_dapo", "trainer.epochs=1", f"trainer.override_entrypoint={INTEGRATION}"])
    main_dapo.main()
    assert integration == [{"config_cls": main_dapo.DAPOConfig, "trainer_cls": main_dapo.DAPOTrainer}]
