import pickle

import numpy as np
import pytest
import torch
from PIL import Image

from app.federated.core import fedavg
from app.ml.checkpoints import load_checkpoint, save_checkpoint
from app.ml.models import configure_stage, create_densenet121, load_arrays, state_to_arrays
from app.ml.transforms import HEDShift, MultiCrop, get_train_transforms


@pytest.fixture(scope="module")
def model():
    return create_densenet121(pretrained=False)


def test_stages_unfreeze_expected_parameters(model):
    configure_stage(model, "head")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("classifier") for n in trainable)

    configure_stage(model, "finetune")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("denseblock4" in n for n in trainable)
    assert not any("denseblock3" in n for n in trainable)


def test_array_round_trip(model):
    other = create_densenet121(pretrained=False)
    load_arrays(other, state_to_arrays(model))
    for a, b in zip(model.state_dict().values(), other.state_dict().values()):
        assert torch.equal(a, b)


def test_fedavg_weights_and_integer_buffers():
    a = [np.array([0.0, 0.0], dtype=np.float32), np.array(3, dtype=np.int64)]
    b = [np.array([3.0, 6.0], dtype=np.float32), np.array(5, dtype=np.int64)]
    result = fedavg([(a, 1), (b, 2)])
    assert np.allclose(result[0], [2.0, 4.0])
    assert result[0].dtype == np.float32
    assert result[1] == 5 and result[1].dtype == np.int64


def test_checkpoint_round_trip_is_weights_only(settings, model):
    path = settings.checkpoints_dir / "model.pth"
    save_checkpoint(path, model, threshold=np.float64(0.42), history=[{"auc": np.float32(0.9)}])
    torch.load(path, weights_only=True)  # must not raise
    checkpoint = load_checkpoint(path)
    assert checkpoint["threshold"] == pytest.approx(0.42)


def test_untrusted_pickle_checkpoint_is_refused(tmp_path, settings):
    path = tmp_path / "outside.pth"
    torch.save({"model_state_dict": {}, "evil": np.float64(1.0)}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path)


@pytest.mark.parametrize("size", [(700, 460), (700, 456), (300, 300), (100, 400)])
def test_multicrop_shape(size):
    image = Image.new("RGB", size, (200, 120, 180))
    assert MultiCrop(crops=3)(image).shape == (3, 3, 224, 224)


def test_train_transform_shape_with_stain_shift():
    image = Image.new("RGB", (700, 460), (200, 120, 180))
    assert get_train_transforms(hospital_id=1, stain_shift=True)(image).shape == (3, 224, 224)


def test_identity_hed_shift_preserves_image():
    image = torch.rand(3, 16, 16) * 0.9 + 0.05
    assert torch.allclose(HEDShift()(image), image, atol=1e-4)
