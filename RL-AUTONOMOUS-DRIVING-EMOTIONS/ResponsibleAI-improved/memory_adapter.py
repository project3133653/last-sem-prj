"""Pilot only. Fit the two previously inactive actor inputs on archived BC examples."""
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from config import ROOT

EXAMPLES = ROOT / "runs/actor-collect-20261217-113000-205579/examples.npz"
SAVED_COLUMNS = ROOT / "runs/memory-pilot-20261217-231053-784148/history_columns.npy"


def history_slots(policy):
    spaces = policy.observation_space.spaces
    offset = sum(int(np.prod(spaces[k].shape)) for k in list(spaces)[:list(spaces).index("traffic")])
    return slice(offset + 12, offset + 14)


def load_columns(model, path=SAVED_COLUMNS):
    """Restore the pilot's frozen V/M weights on the original PPO+BC reference."""
    columns = np.load(path, allow_pickle=False)
    weights = model.policy.mlp_extractor.policy_net[0].weight
    slots = history_slots(model.policy)
    if columns.shape != weights[:, slots].shape or not np.isfinite(columns).all():
        raise ValueError(f"Invalid saved history columns: {path}")
    with torch.no_grad():
        weights[:, slots].copy_(torch.as_tensor(columns, device=weights.device))


def fit_columns(model, seed=100):
    """Teach risk cues via synthetic masking. No evaluation data or control rules."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = model.policy
    policy.requires_grad_(False)
    # Use the actual SB3 feature order. Only the two dormant input columns change.
    spaces = policy.observation_space.spaces
    with np.load(EXAMPLES) as examples:
        states = {k: examples[k].copy() for k in spaces}
        actions = examples["actions"].copy()
    traffic = states["traffic"]
    assert not traffic[:, -2:].any()
    conflict = traffic[:, 5] > 0
    roadside = (~conflict) & (traffic[:, 6] < 15/60)
    # Replace some visible evidence with synthetic history, while retaining
    # the action labels of the original teacher. Include low-risk clear examples.
    history = rng.uniform(0, 0.2, (len(actions), 2))
    history[conflict, 0] = rng.uniform(.42, 1., conflict.sum())
    history[roadside, 1] = rng.uniform(.46, 1., roadside.sum())
    traffic[:, -2:] = history
    masked = conflict | roadside
    traffic[masked, 5:7] = [0, 1]
    traffic[masked, 11] = 0
    obs = {k: torch.from_numpy(v) for k, v in states.items()}
    x = policy.extract_features(obs)
    slots = history_slots(policy)
    assert torch.equal(x[:, slots], obs["traffic"][:, -2:])
    net = policy.mlp_extractor.policy_net
    weights = net[0].weight
    old = weights.clone()
    columns = torch.nn.Parameter(torch.zeros_like(weights[:, slots]))
    opt = torch.optim.Adam([columns], lr=.06)
    y = torch.from_numpy(actions).long()
    with torch.no_grad():
        weights[:, slots] = 0.
        fixed = net[0](x)
    tail = net[1:]
    for _ in range(30):
        for idx in torch.randperm(len(y)).split(256):
            logits = policy.action_net(tail(fixed[idx] + x[idx, slots] @ columns.T))
            loss = cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        weights[:, slots] = columns
        old[:, slots] = columns
        assert torch.equal(old, weights)
    return columns.detach().numpy()
