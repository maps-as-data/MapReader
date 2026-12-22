from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import timm
import torch
import transformers
from torchvision import models
from transformers import AutoImageProcessor, AutoModelForImageClassification

from mapreader import AnnotationsLoader, ClassifierContainer
from mapreader.classify.datasets import PatchDataset


@pytest.fixture
def sample_dir():
    return Path(__file__).resolve().parent.parent / "sample_files"


@pytest.fixture
def inputs(sample_dir):
    annots = AnnotationsLoader()
    annots.load(
        f"{sample_dir}/test_annots.csv",
        remove_broken=False,
        ignore_broken=True,
    )
    dataloaders = annots.create_dataloaders(batch_size=8)
    return annots, dataloaders


@pytest.fixture
def infer_inputs(sample_dir):
    infer_dict = {
        "image_id": ["cropped_74488689.png"],
        "image_path": [f"{sample_dir}/cropped_74488689.png"],
    }
    infer_df = pd.DataFrame.from_dict(infer_dict, orient="columns")
    infer = PatchDataset(infer_df, transform="val")
    return infer


@pytest.fixture
def load_classifier(sample_dir):
    classifier = ClassifierContainer(
        None, None, None, load_path=f"{sample_dir}/test.pkl"
    )
    return classifier


# test loading model using model name as string


@pytest.mark.dependency(name="models_by_string", scope="session")
def test_init_models_string(inputs, infer_inputs):
    annots, dataloaders = inputs
    for model2test in [
        ["resnet18", models.ResNet],
        ["alexnet", models.AlexNet],
        ["vgg11", models.VGG],
        ["squeezenet1_0", models.SqueezeNet],
        ["densenet121", models.DenseNet],
        ["inception_v3", models.Inception3],
    ]:
        model, model_type = model2test
        classifier = ClassifierContainer(
            model, labels_map=annots.labels_map, dataloaders=dataloaders
        )
        assert isinstance(classifier.model, model_type)
        assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
        classifier = ClassifierContainer(model, labels_map=annots.labels_map)
        assert isinstance(classifier.model, model_type)
        assert classifier.dataloaders == {}


def test_init_models_string_errors(inputs):
    annots, dataloaders = inputs
    with pytest.raises(NotImplementedError, match="Invalid model name"):
        ClassifierContainer(
            "resnext101_32x8d", labels_map=annots.labels_map, dataloaders=dataloaders
        )


# test loading model (e.g. resnet18) using torch load


def test_init_resnet18_torch(inputs):
    annots, dataloaders = inputs
    my_model = models.resnet18(weights="DEFAULT")
    assert isinstance(my_model, models.ResNet)  # sanity check
    num_input_features = my_model.fc.in_features
    my_model.fc = torch.nn.Linear(num_input_features, len(annots.labels_map))
    classifier = ClassifierContainer(
        my_model, labels_map=annots.labels_map, dataloaders=dataloaders
    )  # resnet18 as nn.Module
    assert isinstance(classifier.model, models.ResNet)
    assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
    classifier = ClassifierContainer(my_model, labels_map=annots.labels_map)
    assert isinstance(classifier.model, models.ResNet)
    assert classifier.dataloaders == {}


# test loading model from pickle file using torch load


def test_init_resnet18_pickle(inputs, sample_dir):
    annots, dataloaders = inputs
    my_model = torch.load(f"{sample_dir}/model_test.pkl", weights_only=False)
    assert isinstance(my_model, models.ResNet)  # sanity check
    classifier = ClassifierContainer(
        my_model, labels_map=annots.labels_map, dataloaders=dataloaders
    )  # resnet18 as pkl (from sample files)
    assert isinstance(classifier.model, models.ResNet)
    assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
    classifier = ClassifierContainer(my_model, labels_map=annots.labels_map)
    assert isinstance(classifier.model, models.ResNet)
    assert classifier.dataloaders == {}


# test loading model from hugging face


@pytest.mark.dependency(name="hf_models", scope="session")
def test_init_resnet18_hf(inputs):
    annots, dataloaders = inputs
    AutoImageProcessor.from_pretrained("microsoft/resnet-18")
    my_model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-18")
    model_type = transformers.models.resnet.ResNetForImageClassification
    assert isinstance(my_model, model_type)  # sanity check
    classifier = ClassifierContainer(
        my_model, labels_map=annots.labels_map, dataloaders=dataloaders
    )
    assert isinstance(classifier.model, model_type)
    assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
    classifier = ClassifierContainer(my_model, labels_map=annots.labels_map)
    assert isinstance(classifier.model, model_type)
    assert classifier.dataloaders == {}


def test_init_resnet18_hf_repo_id(inputs):
    annots, dataloaders = inputs
    classifier = ClassifierContainer(
        "microsoft/resnet-18",
        labels_map=annots.labels_map,
        dataloaders=dataloaders,
        huggingface=True,
    )
    model_type = transformers.models.resnet.ResNetForImageClassification
    assert isinstance(classifier.model, model_type)
    assert classifier.model.config.num_labels == len(annots.labels_map)
    assert classifier.model.config.id2label == annots.labels_map
    assert classifier.input_size == (224, 224)
    assert classifier.is_inception is False
    classifier.model_summary()


TINY_HF_MODEL = "hf-internal-testing/tiny-random-ResNetForImageClassification"


@pytest.fixture
def tiny_hf_model_dir(tmp_path):
    """Save the tiny test model, with an optional dtype and image processor, to a local folder."""

    def _make(dtype=None, processor=None):
        model = AutoModelForImageClassification.from_pretrained(TINY_HF_MODEL)
        if dtype is not None:
            model = model.to(dtype)
        model.save_pretrained(tmp_path / "model")
        if processor is None:
            processor = AutoImageProcessor.from_pretrained(TINY_HF_MODEL)
        processor.save_pretrained(tmp_path / "model")
        return str(tmp_path / "model")

    return _make


def test_init_hf_half_precision_weights_load_as_float32(tiny_hf_model_dir):
    model_dir = tiny_hf_model_dir(dtype=torch.float16)
    classifier = ClassifierContainer(
        model_dir, labels_map={0: "a", 1: "b"}, huggingface=True
    )
    assert all(p.dtype == torch.float32 for p in classifier.model.parameters())


def test_init_hf_input_size_uses_crop_size(tiny_hf_model_dir):
    processor = transformers.DeiTImageProcessor(
        size={"height": 256, "width": 256},
        crop_size={"height": 224, "width": 224},
        do_center_crop=True,
    )
    model_dir = tiny_hf_model_dir(processor=processor)
    classifier = ClassifierContainer(
        model_dir, labels_map={0: "a", 1: "b"}, huggingface=True
    )
    assert classifier.input_size == (224, 224)


def test_init_hf_input_size_argument(tiny_hf_model_dir):
    model_dir = tiny_hf_model_dir()
    classifier = ClassifierContainer(
        model_dir,
        labels_map={0: "a", 1: "b"},
        input_size=(384, 384),
        huggingface=True,
    )
    assert classifier.input_size == (384, 384)


@pytest.mark.parametrize(
    "labels_map",
    [{1: "a", 2: "b"}, {0: "a", 1: "a"}],
    ids=["keys_not_from_zero", "duplicate_labels"],
)
def test_init_hf_invalid_labels_map(tiny_hf_model_dir, labels_map):
    model_dir = tiny_hf_model_dir()
    with pytest.raises(ValueError, match="labels_map"):
        ClassifierContainer(model_dir, labels_map=labels_map, huggingface=True)


# test loading model using timm


def test_init_resnet18_timm(inputs):
    annots, dataloaders = inputs
    my_model = timm.create_model(
        "resnet18", pretrained=True, num_classes=len(annots.labels_map)
    )
    assert isinstance(my_model, timm.models.ResNet)  # sanity check
    classifier = ClassifierContainer(
        my_model, labels_map=annots.labels_map, dataloaders=dataloaders
    )
    assert isinstance(classifier.model, timm.models.ResNet)
    assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
    classifier = ClassifierContainer(my_model, labels_map=annots.labels_map)
    assert isinstance(classifier.model, timm.models.ResNet)
    assert classifier.dataloaders == {}


# @pytest.mark.dependency(name="timm_models", scope="session")
# def test_init_models_timm(inputs):
#    annots, dataloaders = inputs
#    for model2test in [
#        ["resnest50d_4s2x40d", timm.models.ResNet],
#        ["resnest101e", timm.models.ResNet],
#        ["resnext101_32x8d.fb_swsl_ig1b_ft_in1k", timm.models.ResNet],
#        ["resnet152", timm.models.ResNet],
#        ["tf_efficientnet_b3.ns_jft_in1k", timm.models.EfficientNet],
#        ["swin_base_patch4_window7_224", timm.models.swin_transformer.SwinTransformer],
#        ["vit_base_patch16_224", timm.models.vision_transformer.VisionTransformer],
#    ]:  # these are models from 2021 paper
#        model, model_type = model2test
#        my_model = timm.create_model(
#            model, pretrained=True, num_classes=len(annots.labels_map)
#        )
#        assert isinstance(my_model, model_type)
#        classifier = ClassifierContainer(
#            my_model, labels_map=annots.labels_map, dataloaders=dataloaders
#        )
#        assert isinstance(classifier.model, model_type)
#        assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
#        classifier = ClassifierContainer(my_model, labels_map=annots.labels_map)
#        assert isinstance(classifier.model, model_type)
#        assert classifier.dataloaders == {}


# test loading object from pickle file


def test_load_no_dataloaders(inputs, sample_dir):
    annots, dataloaders = inputs
    classifier = ClassifierContainer(
        None, None, None, load_path=f"{sample_dir}/test.pkl"
    )
    assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
    assert classifier.labels_map == annots.labels_map
    assert isinstance(classifier.model, models.ResNet)

    # without explicitly passing dataloaders as None
    classifier = ClassifierContainer(None, None, load_path=f"{sample_dir}/test.pkl")
    assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
    assert classifier.labels_map == annots.labels_map
    assert isinstance(classifier.model, models.ResNet)


def test_load_w_dataloaders(inputs, sample_dir):
    annots, dataloaders = inputs
    # rename keys
    dataloaders["new_train"] = dataloaders.pop("train")
    dataloaders["new_val"] = dataloaders.pop("val")
    dataloaders["new_test"] = dataloaders.pop("test")

    classifier = ClassifierContainer(
        None, None, dataloaders=dataloaders, load_path=f"{sample_dir}/test.pkl"
    )
    assert all(
        k in classifier.dataloaders.keys()
        for k in ["train", "test", "val", "new_train", "new_test", "new_val"]
    )
    assert classifier.labels_map == annots.labels_map
    assert isinstance(classifier.model, models.ResNet)


def _tiny_classifier():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3, 2))
    return ClassifierContainer(model, labels_map={0: "a", 1: "b"})


def _optimizer_step(classifier):
    classifier.optimizer.zero_grad()
    classifier.model(torch.ones(4, 3, 1, 1)).sum().backward()
    classifier.optimizer.step()


def _model_param_ids(classifier):
    return {id(param) for param in classifier.model.parameters()}


def _optimizer_param_ids(classifier):
    return {
        id(param)
        for group in classifier.optimizer.param_groups
        for param in group["params"]
    }


def test_load_links_optimizer(tmp_path):
    classifier = _tiny_classifier()
    classifier.initialize_optimizer()
    classifier.initialize_scheduler()
    _optimizer_step(classifier)  # so the optimizer has state to keep
    classifier.save(f"{tmp_path}/test.pkl")
    exp_avgs = [
        classifier.optimizer.state[param]["exp_avg"].clone()
        for param in classifier.model.parameters()
    ]

    loaded = ClassifierContainer(None, None, None, load_path=f"{tmp_path}/test.pkl")
    assert not hasattr(loaded, "optimizer_param_names")
    assert _optimizer_param_ids(loaded) == _model_param_ids(loaded)
    assert loaded.scheduler.optimizer is loaded.optimizer
    for param, exp_avg in zip(loaded.model.parameters(), exp_avgs):
        assert torch.equal(loaded.optimizer.state[param]["exp_avg"], exp_avg)

    before = [param.detach().clone() for param in loaded.model.parameters()]
    _optimizer_step(loaded)
    assert any(not torch.equal(a, b) for a, b in zip(before, loaded.model.parameters()))


def test_load_links_optimizer_layerwise_lrs(tmp_path):
    classifier = _tiny_classifier()
    params2optimize = classifier.generate_layerwise_lrs(min_lr=1e-4, max_lr=1e-3)
    classifier.initialize_optimizer(params2optimize=params2optimize)
    classifier.save(f"{tmp_path}/test.pkl")

    loaded = ClassifierContainer(None, None, None, load_path=f"{tmp_path}/test.pkl")
    assert len(loaded.optimizer.param_groups) == 2
    assert _optimizer_param_ids(loaded) == _model_param_ids(loaded)


def test_load_earlier_file(tmp_path, capfd):
    # files saved before the optimizer's parameter names were recorded
    classifier = _tiny_classifier()
    classifier.initialize_optimizer()
    classifier.save(f"{tmp_path}/test.pkl")
    obj = joblib.load(f"{tmp_path}/test.pkl")
    del obj["optimizer_param_names"]
    joblib.dump(obj, f"{tmp_path}/test.pkl")

    loaded = ClassifierContainer(None, None, None, load_path=f"{tmp_path}/test.pkl")
    out, _ = capfd.readouterr()
    assert "[WARNING] This file was saved by an earlier version" in out
    assert not _optimizer_param_ids(loaded) & _model_param_ids(loaded)


def test_load_no_optimizer(tmp_path, capfd):
    classifier = _tiny_classifier()
    classifier.save(f"{tmp_path}/test.pkl")
    loaded = ClassifierContainer(None, None, None, load_path=f"{tmp_path}/test.pkl")
    out, _ = capfd.readouterr()
    assert loaded.optimizer is None
    assert "[WARNING]" not in out


def test_init_load(inputs, load_classifier):
    annots, dataloaders = inputs
    classifier = load_classifier
    assert all(k in classifier.dataloaders.keys() for k in ["train", "test", "val"])
    assert classifier.labels_map == annots.labels_map
    assert isinstance(classifier.model, models.ResNet)


def test_add_loss_fn(load_classifier):
    classifier = load_classifier
    classifier.add_loss_fn("bce")  # loss function as str
    assert isinstance(classifier.loss_fn, torch.nn.BCELoss)
    loss_fn = torch.nn.L1Loss()
    classifier.add_loss_fn(loss_fn)
    assert isinstance(classifier.loss_fn, torch.nn.L1Loss)


def test_initialize_optimizer(load_classifier):
    classifier = load_classifier
    classifier.initialize_optimizer("sgd")
    assert isinstance(classifier.optimizer, torch.optim.SGD)

    params2optimize = classifier.generate_layerwise_lrs(
        min_lr=1e-4, max_lr=1e-3, spacing="geomspace"
    )
    classifier.initialize_optimizer("adam", params2optimize)
    assert isinstance(classifier.optimizer, torch.optim.Adam)


def test_initialize_scheduler(load_classifier):
    classifier = load_classifier
    classifier.initialize_optimizer()
    classifier.initialize_scheduler(
        scheduler_param_dict={"step_size": 5, "gamma": 0.02}
    )
    assert isinstance(classifier.scheduler, torch.optim.lr_scheduler.StepLR)
    assert classifier.scheduler.step_size == 5
    assert classifier.scheduler.gamma == 0.02


def test_calculate_add_metrics(load_classifier):
    classifier = load_classifier
    y_true = np.ones(10)
    np.random.seed(0)
    y_pred = np.random.randint(0, 2, 10)
    y_score = np.random.random_sample((10, 1))
    classifier.calculate_add_metrics(y_true, y_pred, y_score, phase="pytest")
    assert "pytest" in classifier.metrics.keys()
    for metric in ["precision", "recall", "fscore", "support"]:
        for suffix in ["0", "micro", "macro", "weighted"]:
            assert f"{metric}_{suffix}" in classifier.metrics["pytest"].keys()
            assert len(classifier.metrics["pytest"][f"{metric}_{suffix}"]) == 1


def test_save(load_classifier, tmp_path):
    classifier = load_classifier
    classifier.save(save_path=f"{tmp_path}/out.obj")
    assert os.path.isfile(f"{tmp_path}/out.obj")
    assert os.path.isfile(f"{tmp_path}/model_out.obj")


def test_load_dataset(load_classifier, sample_dir):
    classifier = load_classifier
    dataset = PatchDataset(f"{sample_dir}/test_annots_append.csv", "test")
    classifier.load_dataset(dataset, "pytest_set", batch_size=8, shuffle=True)


# errors


def test_init_errors(sample_dir):
    with pytest.raises(
        ValueError, match="``model`` and ``labels_map`` must be defined"
    ):
        ClassifierContainer("VGG", None, None)


def test_loss_fn_errors(load_classifier):
    classifier = load_classifier
    with pytest.raises(NotImplementedError, match="loss function can only be"):
        classifier.add_loss_fn("a fake loss_fn")
    with pytest.raises(ValueError, match="Please pass"):
        classifier.add_loss_fn(0.01)


def test_optimizer_errors(load_classifier):
    classifier = load_classifier
    with pytest.raises(NotImplementedError, match="At present, only"):
        classifier.initialize_optimizer("a fake optimizer")
    with pytest.raises(NotImplementedError, match="must be one of"):
        classifier.generate_layerwise_lrs(1e-4, 1e-3, "a fake spacing")


def test_scheduler_errors(load_classifier):
    classifier = load_classifier
    with pytest.raises(ValueError, match="not yet defined"):
        classifier.initialize_scheduler()
    classifier.initialize_optimizer()
    with pytest.raises(NotImplementedError, match="only StepLR"):
        classifier.initialize_scheduler("a fake scheduler type")


# test train


def test_fake_phase_error(load_classifier):
    classifier = load_classifier
    with pytest.raises(KeyError, match="cannot be found in dataloaders"):
        classifier.train("fake")


def test_missing_optimizer_error(load_classifier):
    classifier = load_classifier
    classifier.optimizer = None
    with pytest.raises(ValueError, match="optimizer should be defined "):
        classifier.train()


def test_missing_scheduler_error(load_classifier):
    classifier = load_classifier
    classifier.initialize_optimizer()
    classifier.scheduler = None
    with pytest.raises(ValueError, match="scheduler should be defined "):
        classifier.train()


def test_missing_loss_fn_error(load_classifier):
    classifier = load_classifier
    classifier.initialize_optimizer()
    classifier.initialize_scheduler()
    classifier.loss_fn = None
    with pytest.raises(ValueError, match="loss function should be defined "):
        classifier.train()


# test inference w/ various models and model-types


@pytest.mark.dependency(depends=["models_by_string"], scope="session")
def test_infer_models_by_string(inputs, infer_inputs):
    annots, dataloaders = inputs
    for model in [
        "resnet18",
        "alexnet",
        "vgg11",
        "squeezenet1_0",
        "densenet121",
        "inception_v3",
    ]:
        classifier = ClassifierContainer(
            model, labels_map=annots.labels_map, dataloaders=dataloaders
        )
        classifier.add_loss_fn()
        classifier.initialize_optimizer()
        classifier.initialize_scheduler()
        classifier.load_dataset(infer_inputs, set_name="infer")
        classifier.inference("infer")


def test_infer_to_iiif_annotations(inputs, infer_inputs, tmp_path):
    annots, dataloaders = inputs
    classifier = ClassifierContainer(
        "resnet18", labels_map=annots.labels_map, dataloaders=dataloaders
    )
    classifier.add_loss_fn()
    classifier.initialize_optimizer()
    classifier.initialize_scheduler()

    infer_inputs.patch_df["parent_id"] = "parent.png"
    infer_inputs.patch_df["pixel_bounds"] = [(0, 0, 100, 100)]
    classifier.load_dataset(infer_inputs, set_name="infer")
    classifier.inference("infer")

    parent_df = pd.DataFrame(
        {"iiif_image_id": ["https://example.com/iiif/2/parent"]},
        index=["parent.png"],
    )
    classifier.to_iiif_annotations("infer", parent_df, f"{tmp_path}/out.json")
    assert os.path.exists(f"{tmp_path}/out.json")

    with open(f"{tmp_path}/out.json") as f:
        annotations = json.load(f)
    assert isinstance(annotations, list)
    assert len(annotations) == 1

    annotation = annotations[0]
    assert annotation["motivation"] == "classifying"
    assert annotation["body"]["type"] == "TextualBody"
    assert annotation["body"]["value"] in annots.labels_map.values()
    assert "score" in annotation["body"]
    assert annotation["target"]["source"]["id"] == "https://example.com/iiif/2/parent"
    assert annotation["target"]["selector"]["type"] == "SvgSelector"


def test_infer_to_iiif_annotations_missing_column_error(inputs, infer_inputs, tmp_path):
    annots, dataloaders = inputs
    classifier = ClassifierContainer(
        "resnet18", labels_map=annots.labels_map, dataloaders=dataloaders
    )
    classifier.add_loss_fn()
    classifier.initialize_optimizer()
    classifier.initialize_scheduler()
    classifier.load_dataset(infer_inputs, set_name="infer")
    classifier.inference("infer")

    parent_df = pd.DataFrame(index=["parent.png"])
    with pytest.raises(ValueError, match="iiif_image_id"):
        classifier.to_iiif_annotations("infer", parent_df, f"{tmp_path}/out.json")


@pytest.mark.dependency(depends=["hf_models"], scope="session")
def test_infer_hf_models(inputs, infer_inputs):
    annots, dataloaders = inputs
    AutoImageProcessor.from_pretrained("microsoft/resnet-18")
    my_model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-18")
    classifier = ClassifierContainer(
        my_model, labels_map=annots.labels_map, dataloaders=dataloaders
    )
    classifier.add_loss_fn()
    classifier.initialize_optimizer()
    classifier.initialize_scheduler()
    classifier.load_dataset(infer_inputs, set_name="infer")
    classifier.inference("infer")


@pytest.mark.dependency(depends=["timm_models"], scope="session")
def test_infer_timm_models(inputs, infer_inputs):
    annots, dataloaders = inputs
    for model in [
        "resnest50d_4s2x40d",
        "resnest101e",
        "resnext101_32x8d.fb_swsl_ig1b_ft_in1k",
        "resnet152",
        "tf_efficientnet_b3.ns_jft_in1k",
        "swin_base_patch4_window7_224",
        "vit_base_patch16_224",
    ]:  # these are models from 2021 paper
        my_model = timm.create_model(
            model, pretrained=True, num_classes=len(annots.labels_map)
        )
        classifier = ClassifierContainer(
            my_model, labels_map=annots.labels_map, dataloaders=dataloaders
        )
        classifier.add_loss_fn()
        classifier.initialize_optimizer()
        classifier.initialize_scheduler()
        classifier.load_dataset(infer_inputs, set_name="infer")
        classifier.inference("infer")
