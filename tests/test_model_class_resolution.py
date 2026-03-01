"""Tests for model-class resolution helpers."""

from unittest.mock import patch

import pytest

import mini_trainer.utils as utils


class DummyConfig:
    """Synthetic config class for mapping tests."""


class DummyCausalModel:
    """Synthetic causal model class."""


class DummyConditionalModel:
    """Synthetic conditional-generation model class."""


@patch("mini_trainer.utils.AutoConfig.from_pretrained")
def test_model_class_resolution_uses_trust_remote_code(mock_from_pretrained, monkeypatch):
    """Resolver should pass trust_remote_code through AutoConfig loading."""
    mock_from_pretrained.return_value = DummyConfig()
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_CAUSAL_LM_MAPPING", {DummyConfig: DummyCausalModel})
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING", {}, raising=False)
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_VISION_2_SEQ_MAPPING", {}, raising=False)
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING", {}, raising=False)

    model_class = utils.get_model_class_from_config("dummy/model", trust_remote_code=True)

    mock_from_pretrained.assert_called_once_with("dummy/model", trust_remote_code=True)
    assert model_class is DummyCausalModel


@patch("mini_trainer.utils.AutoConfig.from_pretrained")
def test_model_class_resolution_supports_conditional_generation(mock_from_pretrained, monkeypatch):
    """Resolver should find non-causal model classes in alternate mappings."""
    mock_from_pretrained.return_value = DummyConfig()
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_CAUSAL_LM_MAPPING", {})
    monkeypatch.setattr(
        utils.auto_models,
        "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING",
        {DummyConfig: DummyConditionalModel},
        raising=False,
    )
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_VISION_2_SEQ_MAPPING", {}, raising=False)
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING", {}, raising=False)

    model_class = utils.get_model_class_from_config("dummy/model", trust_remote_code=False)

    assert model_class is DummyConditionalModel


@patch("mini_trainer.utils.AutoConfig.from_pretrained")
def test_model_class_resolution_raises_for_unsupported_config(mock_from_pretrained, monkeypatch):
    """Resolver should raise an actionable error for unsupported config classes."""
    mock_from_pretrained.return_value = DummyConfig()
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_CAUSAL_LM_MAPPING", {})
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING", {}, raising=False)
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_VISION_2_SEQ_MAPPING", {}, raising=False)
    monkeypatch.setattr(utils.auto_models, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING", {}, raising=False)

    with pytest.raises(ValueError, match="Model config class DummyConfig is not supported"):
        utils.get_model_class_from_config("dummy/model")
