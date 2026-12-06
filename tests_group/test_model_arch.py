"""Kiểm tra khóa tùy chọn `model.arch` của mario_ppo/model.py (tệp thêm của nhóm).

    python -m pytest -q tests_group/test_model_arch.py
"""
import pytest
import torch

from mario_ppo.model import ActorCritic


def test_default_arch_is_the_nature_cnn_of_the_submitted_checkpoints():
    """Không đặt arch thì mạng giống hệt bản cũ: cùng tên tham số và kích thước, nên ba checkpoint nộp vẫn nạp được."""
    default, nature = ActorCritic(7, in_channels=4), ActorCritic(7, in_channels=4, arch="nature")
    shapes = {k: v.shape for k, v in default.state_dict().items()}
    assert shapes == {k: v.shape for k, v in nature.state_dict().items()}
    assert shapes["body.0.weight"] == (32, 4, 8, 8) and shapes["body.7.weight"] == (512, 64 * 7 * 7)
    assert sum(p.numel() for p in default.parameters()) == 1_688_232


@pytest.mark.parametrize("n_actions", [5, 7])
def test_impala_keeps_the_forward_and_act_interface(n_actions):
    model = ActorCritic(n_actions, in_channels=4, arch="impala")
    obs = torch.randint(0, 256, (3, 4, 84, 84), dtype=torch.uint8)
    logits, value = model(obs)
    assert logits.shape == (3, n_actions) and value.shape == (3,)
    action, logp, v = model.act(obs)
    assert action.shape == (3,) and logp.shape == (3,) and v.shape == (3,)
    assert action.dtype == torch.long and int(action.max()) < n_actions
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()


def test_impala_round_trips_through_a_state_dict_and_rejects_unknown_arch():
    a, b = ActorCritic(7, arch="impala"), ActorCritic(7, arch="impala")
    b.load_state_dict(a.state_dict())
    obs = torch.randint(0, 256, (2, 4, 84, 84), dtype=torch.uint8)
    assert torch.equal(a(obs)[0], b(obs)[0])
    with pytest.raises(RuntimeError):  # checkpoint IMPALA không nạp vào mạng Nature
        ActorCritic(7).load_state_dict(a.state_dict())
    with pytest.raises(ValueError):
        ActorCritic(7, arch="resnet")
