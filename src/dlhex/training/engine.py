"""Batched normalized displacement regression. No test-set access."""

import time

import torch

from dlhex.transforms import rotations, transform

from .losses import displacement_mse


def load_tensors(arrays, device):
    x, y = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in arrays)
    if len(x) == 0 or y.shape != (len(x), 3):
        raise ValueError("Expected matching clouds and (n,3) targets")
    return x, y


def epoch(
    model, tensors, batch_size, *, optimizer=None, rotate=False, seed=0, loss_fn=displacement_mse
):
    x, y = tensors
    train = optimizer is not None
    if not train and rotate:
        raise ValueError("Augmentation is training-only")
    model.train(train)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    order = torch.randperm(len(x), generator=rng, device=x.device) if train else None
    total = torch.zeros(4, device=x.device, dtype=torch.float64)
    started = time.perf_counter()
    for start in range(0, len(x), batch_size):
        sl = slice(start, start + batch_size)
        ids = order[sl] if train else sl
        features, labels = x[ids], y[ids]
        rotation = rotations(len(features), x.device, rng) if rotate else None
        features, target, scale = transform(features, labels, rotation)
        with torch.set_grad_enabled(train):
            if train:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = loss_fn(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite displacement loss")
            if train:
                loss.backward()
                norm = torch.nn.utils.get_total_norm(
                    [p.grad for p in model.parameters() if p.grad is not None],
                    error_if_nonfinite=True,
                )
                optimizer.step()
            else:
                norm = loss.new_zeros(())
        error = prediction.detach() - target
        total += len(features) * torch.stack(
            (
                loss.detach(),
                error.abs().mean(),
                torch.linalg.vector_norm(error * scale, dim=-1).mean(),
                norm,
            )
        )
    mse, mae, l2, grad = (total / len(x)).tolist()
    elapsed = time.perf_counter() - started
    result = {
        "loss": mse,
        "mse_component": mse / 3,
        "mae_component": mae,
        "mean_l2_original_units": l2,
        "seconds": elapsed,
        "samples_per_sec": len(x) / elapsed,
    }
    if train:
        result["grad_norm"] = grad
    return result
