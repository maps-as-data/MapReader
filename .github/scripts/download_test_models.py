"""Download the pretrained models used by the unit tests.

Run in CI before the tests, so the models can be cached between runs and the tests
themselves can run with ``HF_HUB_OFFLINE=1``. Keep this in step with the tests: a test
that needs a model missing from here will fail in CI.
"""

from __future__ import annotations

from torchvision import models
from transformers import AutoImageProcessor, AutoModelForImageClassification

# tests/test_classify/test_classifier.py::test_init_resnet18_torch
models.resnet18(weights="DEFAULT")

# tests/test_classify/test_classifier.py (Hugging Face model tests)
hf_model = "hf-internal-testing/tiny-random-ResNetForImageClassification"
AutoImageProcessor.from_pretrained(hf_model)
AutoModelForImageClassification.from_pretrained(hf_model)
