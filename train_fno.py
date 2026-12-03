"""
2D Fourier Neural Operator (FNO-2D) training pipeline for coupled thermo-fluid surrogates.

Reads parametric 2D CFD simulation arrays (hvac_inputs.npy, room_fields.npy), performs
a deterministic 80/10/10 train/validation/test split, applies leak-free Min-Max scaling
with spatial broadcast conditioning, trains a dense FNO-2D model with relative L2 loss,
restores the best validation checkpoint, evaluates held-out physical test metrics, and
exports C-contiguous weights to a pickle-free .npz archive.
"""

import copy
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for the FNO-2D training and export pipeline."""

    in_channels: int = 2       # Broadcast inlet parameters: [V_in, T_in]
    out_channels: int = 3      # Steady-state output fields: [Vx, Vy, T]
    nx: int = 64
    ny: int = 64

    # Dense spectral layers (no factorization/norm) for portable CPU inference
    n_modes: Tuple[int, int] = (16, 16)
    hidden_channels: int = 64

    # Optimization and split settings
    epochs: int = 150
    batch_size: int = 16
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    seed: int = 42

    # Inlet slice coordinates matching generate_parametric_cfd.py
    inlet_y_slice: Tuple[int, int] = (50, 58)
    inlet_x_idx: int = 0

    # Dataset and artifact paths
    inputs_path: str = "hvac_inputs.npy"
    fields_path: str = "room_fields.npy"
    output_weights_path: str = "weights_real_v2.npz"


def set_seed(seed: int) -> None:
    """Fix NumPy and PyTorch RNG seeds for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_channel_relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute batch-size-invariant mean per-channel spatial relative L2 error."""
    diff_norm = torch.linalg.vector_norm(pred - target, ord=2, dim=(2, 3))
    target_norm = torch.linalg.vector_norm(target, ord=2, dim=(2, 3)).clamp_min(1e-12)
    return (diff_norm / target_norm).mean()


def prepare_dataloaders(
    config: TrainConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, torch.Tensor]]:
    """
    Load CFD arrays, split into train/val/test before scaling, fit per-parameter
    and per-channel Min-Max bounds strictly on the training split, and encode
    normalized inlet parameters via uniform spatial broadcasting.
    """
    hvac_data = np.load(config.inputs_path)
    room_data = np.load(config.fields_path)

    # Extract scalar boundary conditions [V_in, T_in] from the left-wall inlet slice
    y0, y1 = config.inlet_y_slice
    v_in = hvac_data[:, 0, y0:y1, config.inlet_x_idx].mean(axis=1)
    t_in = hvac_data[:, 1, y0:y1, config.inlet_x_idx].mean(axis=1)

    params = torch.as_tensor(np.stack([v_in, t_in], axis=1), dtype=torch.float32)
    y_tensor = torch.as_tensor(room_data, dtype=torch.float32)

    # Deterministic 80/10/10 train/validation/test split prior to normalization
    n_samples = params.shape[0]
    perm = torch.randperm(
        n_samples, generator=torch.Generator().manual_seed(config.seed)
    )
    n_train = int(config.train_ratio * n_samples)
    n_val = int(config.val_ratio * n_samples)

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    # Fit Min-Max scaling bounds strictly on the training split (zero data leakage)
    x_min = params[train_idx].amin(dim=0)  # (2,)
    x_max = params[train_idx].amax(dim=0)  # (2,)
    y_min = y_tensor[train_idx].amin(dim=(0, 2, 3), keepdim=True)  # (1, 3, 1, 1)
    y_max = y_tensor[train_idx].amax(dim=(0, 2, 3), keepdim=True)  # (1, 3, 1, 1)

    if not (torch.all(x_max > x_min) and torch.all(y_max > y_min)):
        raise ValueError("Degenerate constant feature or target channel in training split.")

    print(
        f"Split sizes -> Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}"
    )
    print("\nTraining-split scaling constants (sync these with app.py):")
    print(f"  X_MIN = {tuple(x_min.tolist())}")
    print(f"  X_MAX = {tuple(x_max.tolist())}")
    print(f"  Y_MIN = {y_min.flatten().tolist()}")
    print(f"  Y_MAX = {y_max.flatten().tolist()}\n")

    def encode_inputs(idx: torch.Tensor) -> torch.Tensor:
        p_norm = (params[idx] - x_min) / (x_max - x_min)
        return p_norm[:, :, None, None].expand(-1, -1, config.ny, config.nx).contiguous()

    def scale_targets(idx: torch.Tensor) -> torch.Tensor:
        return (y_tensor[idx] - y_min) / (y_max - y_min)

    use_pin_memory = torch.cuda.is_available()
    loader_gen = torch.Generator().manual_seed(config.seed)

    train_loader = DataLoader(
        TensorDataset(encode_inputs(train_idx), scale_targets(train_idx)),
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=use_pin_memory,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        TensorDataset(encode_inputs(val_idx), scale_targets(val_idx)),
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        TensorDataset(encode_inputs(test_idx), scale_targets(test_idx)),
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=use_pin_memory,
    )

    stats = {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}
    return train_loader, val_loader, test_loader, stats


def build_model_and_optimizer(
    config: TrainConfig, device: torch.device
) -> Tuple[nn.Module, optim.Optimizer, optim.lr_scheduler.LRScheduler, nn.Module]:
    """Instantiate dense FNO-2D, Adam optimizer, cosine LR schedule, and LpLoss."""
    import neuralop
    from neuralop.models import FNO

    print(f"neuraloperator version: {getattr(neuralop, '__version__', 'unknown')}")

    model = FNO(
        n_modes=config.n_modes,
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        hidden_channels=config.hidden_channels,
        factorization=None,
        norm=None,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.min_learning_rate
    )

    try:
        from neuralop.losses import LpLoss

        criterion: nn.Module = LpLoss(d=2, p=2)
    except ImportError:
        print("neuralop.losses.LpLoss unavailable; falling back to MSELoss.")
        criterion = nn.MSELoss()

    return model, optimizer, scheduler, criterion


def train_model(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> float:
    """Train FNO-2D and restore the checkpoint with lowest validation relative L2 error."""
    best_val_err = float("inf")
    best_state_dict = None

    for epoch in range(config.epochs):
        model.train()
        train_rel_sum = 0.0
        n_train_seen = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            batch_n = inputs.size(0)
            train_rel_sum += mean_channel_relative_l2(outputs.detach(), targets).item() * batch_n
            n_train_seen += batch_n

        scheduler.step()
        avg_train_err = train_rel_sum / max(n_train_seen, 1)

        model.eval()
        val_rel_sum = 0.0
        n_val_seen = 0
        with torch.no_grad():
            for v_inputs, v_targets in val_loader:
                v_inputs = v_inputs.to(device, non_blocking=True)
                v_targets = v_targets.to(device, non_blocking=True)
                v_outputs = model(v_inputs)

                batch_n = v_inputs.size(0)
                val_rel_sum += mean_channel_relative_l2(v_outputs, v_targets).item() * batch_n
                n_val_seen += batch_n

        avg_val_err = val_rel_sum / max(n_val_seen, 1)

        if (epoch + 1) % 10 == 0 or epoch == 0 or (epoch + 1) == config.epochs:
            print(
                f"Epoch [{epoch + 1:3d}/{config.epochs}] "
                f"Train Rel-L2: {avg_train_err:.5f} | Val Rel-L2: {avg_val_err:.5f}"
            )

        if avg_val_err < best_val_err:
            best_val_err = avg_val_err
            best_state_dict = {
                k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                for k, v in model.state_dict().items()
            }

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"\nRestored best validation checkpoint (Val Rel-L2: {best_val_err:.5f}).")

    return best_val_err


@torch.inference_mode()
def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    stats: Dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    """Evaluate unbiased physical-space RMSE and relative L2 error on the held-out test set."""
    model.eval()
    y_min = stats["y_min"].to(device)
    y_max = stats["y_max"].to(device)

    preds_list, targets_list = [], []
    for inputs, targets in test_loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        preds_list.append((model(inputs) * (y_max - y_min) + y_min).cpu())
        targets_list.append((targets * (y_max - y_min) + y_min).cpu())

    preds = torch.cat(preds_list, dim=0)
    targets = torch.cat(targets_list, dim=0)

    channels = [("Velocity_X", "m/s"), ("Velocity_Y", "m/s"), ("Temperature", "K")]
    print("\nHeld-Out Test Set Metrics (Physical Units):")
    for idx, (name, unit) in enumerate(channels):
        p_ch = preds[:, idx]
        t_ch = targets[:, idx]
        rmse = torch.sqrt(torch.mean((p_ch - t_ch) ** 2)).item()
        diff_norm = torch.linalg.vector_norm(p_ch - t_ch, ord=2, dim=(1, 2))
        true_norm = torch.linalg.vector_norm(t_ch, ord=2, dim=(1, 2)).clamp_min(1e-12)
        rel_l2 = (diff_norm / true_norm).mean().item()
        print(f"  {name:11s} | RMSE: {rmse:.4f} {unit:3s} | Mean Rel-L2: {rel_l2:.4%}")


@torch.inference_mode()
def check_temperature_sensitivity(
    model: nn.Module,
    stats: Dict[str, torch.Tensor],
    config: TrainConfig,
    device: torch.device,
) -> None:
    """Verify inlet temperature sensitivity at V=3.0 m/s across [288.15 K, 303.15 K]."""
    model.eval()
    x_min = stats["x_min"].to(device)
    x_max = stats["x_max"].to(device)
    y_min = stats["y_min"].to(device)
    y_max = stats["y_max"].to(device)

    probe = torch.tensor([[3.0, 288.15], [3.0, 303.15]], dtype=torch.float32, device=device)
    x_norm = (probe - x_min) / (x_max - x_min)
    x_grid = x_norm[:, :, None, None].expand(-1, -1, config.ny, config.nx).contiguous()

    pred_phys = model(x_grid) * (y_max - y_min) + y_min
    t_cold, t_hot = pred_phys[0, 2], pred_phys[1, 2]
    diff = (t_hot - t_cold).abs()

    print("\nInlet Temperature Sensitivity Probe (V=3.0 m/s, 288.15 K vs 303.15 K):")
    print(f"  Cold T range: [{t_cold.min().item():.2f}, {t_cold.max().item():.2f}] K")
    print(f"  Hot  T range: [{t_hot.min().item():.2f}, {t_hot.max().item():.2f}] K")
    print(f"  Max  |T_hot - T_cold| (interior): {diff[1:-1, 1:-1].max().item():.2f} K")
    print(f"  Mean |T_hot - T_cold| (jet):      {diff[45:60, 1:40].mean().item():.2f} K")


def export_weights_to_npz(model: nn.Module, save_path: str) -> None:
    """Serialize PyTorch tensor weights as C-contiguous arrays into a pickle-free .npz archive."""
    weights_dict = {
        key: tensor.detach().cpu().resolve_conj().numpy().copy(order="C")
        for key, tensor in model.state_dict().items()
        if torch.is_tensor(tensor)
    }
    np.savez_compressed(save_path, **weights_dict)


def run_training_pipeline(config: TrainConfig = TrainConfig()) -> None:
    """Execute end-to-end FNO-2D training, held-out evaluation, and weight export."""
    set_seed(config.seed)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    print(f"Device: {device} | Seed: {config.seed}")

    train_loader, val_loader, test_loader, stats = prepare_dataloaders(config)
    model, optimizer, scheduler, criterion = build_model_and_optimizer(config, device)
    train_model(model, optimizer, scheduler, criterion, train_loader, val_loader, config, device)
    evaluate_test_set(model, test_loader, stats, device)
    check_temperature_sensitivity(model, stats, config, device)

    export_weights_to_npz(model, save_path=config.output_weights_path)
    print(f"\nSaved pickle-free weights to '{config.output_weights_path}'.")


if __name__ == "__main__":
    run_training_pipeline()