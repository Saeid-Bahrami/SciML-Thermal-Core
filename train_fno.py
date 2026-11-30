"""
2D Fourier Neural Operator (FNO-2D) Training Pipeline for Coupled Fluid-Thermal Surrogates.

Loads parametric 2D CFD simulation tensors, performs leak-free train/test Min-Max
normalization, trains a dense FNO-2D model with relative L2 loss, restores the best
validation checkpoint, and exports C-contiguous weights into a zero-pickle .npz archive.
"""

import copy
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# =============================================================================
# 1. CONFIGURATION & REPRODUCIBILITY
# =============================================================================


@dataclass(frozen=True)
class TrainConfig:
    """Immutable configuration for the FNO-2D training pipeline."""

    # Channel & Grid Dimensions
    in_channels: int = 2      # Inlet boundary channels: Vx, T
    out_channels: int = 3     # Steady-state output fields: Vx, Vy, T
    nx: int = 64
    ny: int = 64

    # Spectral Architecture (dense Fourier layers for portable NumPy/CPU deployment)
    n_modes: Tuple[int, int] = (16, 16)
    hidden_channels: int = 64

    # Optimization & Split Parameters
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 1e-3
    train_split_ratio: float = 0.8
    seed: int = 42

    # I/O Paths (defaults preserve compatibility with existing dataset and inference service)
    inputs_path: str = "hvac_inputs.npy"
    fields_path: str = "room_fields.npy"
    output_weights_path: str = "weights_real_v2.npz"


def set_reproducibility_seed(seed: int) -> None:
    """Seeds NumPy and PyTorch random number generators for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 2. DATA INGESTION & LEAK-FREE NORMALIZATION
# =============================================================================


def m2_prepare_dataloaders(config: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    """
    Loads CFD arrays, performs an 80/20 train/test split prior to scaling, computes
    channel-wise Min-Max bounds exclusively on the training split, and returns
    PyTorch DataLoaders for training and validation.

    Args:
        config: Frozen TrainConfig containing paths, batch size, split ratio, and seed.

    Returns:
        Tuple[DataLoader, DataLoader]: Training and test DataLoaders.
    """
    # 1. Load parametric boundary inputs and steady-state target fields from disk
    hvac_data = np.load(config.inputs_path)
    room_data = np.load(config.fields_path)

    # 2. Convert to float32 tensors with shape (N, C, H, W)
    x_tensor = torch.as_tensor(hvac_data, dtype=torch.float32)
    y_tensor = torch.as_tensor(room_data, dtype=torch.float32)

    # 3. Perform 80/20 train/test split BEFORE computing normalization statistics
    n_samples = x_tensor.shape[0]
    train_size = int(config.train_split_ratio * n_samples)

    x_train, x_test = x_tensor[:train_size], x_tensor[train_size:]
    y_train, y_test = y_tensor[:train_size], y_tensor[train_size:]

    # 4. Compute per-channel Min/Max strictly on the training split (zero data leakage)
    x_min = x_train.amin(dim=(0, 2, 3), keepdim=True)
    x_max = x_train.amax(dim=(0, 2, 3), keepdim=True)

    y_min = y_train.amin(dim=(0, 2, 3), keepdim=True)
    y_max = y_train.amax(dim=(0, 2, 3), keepdim=True)

    # Log training-split scaling constants for inference service synchronization
    print(f"\n[Data Constants | Train Split] X Min (per channel): {x_min.flatten().tolist()}")
    print(f"[Data Constants | Train Split] X Max (per channel): {x_max.flatten().tolist()}")
    print(f"[Data Constants | Train Split] Y Min (per channel): {y_min.flatten().tolist()}")
    print(f"[Data Constants | Train Split] Y Max (per channel): {y_max.flatten().tolist()}\n")

    # 5. Apply training-split Min-Max scaling to [0, 1] on both training and test splits
    eps = 1e-8
    x_train = (x_train - x_min) / (x_max - x_min + eps)
    x_test = (x_test - x_min) / (x_max - x_min + eps)

    y_train = (y_train - y_min) / (y_max - y_min + eps)
    y_test = (y_test - y_min) / (y_max - y_min + eps)

    # 6. Build deterministic DataLoaders
    train_dataset = TensorDataset(x_train, y_train)
    test_dataset = TensorDataset(x_test, y_test)

    generator = torch.Generator().manual_seed(config.seed)
    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=use_pin_memory,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=use_pin_memory,
    )
    return train_loader, test_loader


# =============================================================================
# 3. MODEL, OPTIMIZER & LOSS INITIALIZATION
# =============================================================================


def m3_initialize_model_and_optimizer(
    config: TrainConfig, device: torch.device
) -> Tuple[nn.Module, optim.Optimizer, nn.Module]:
    """
    Initializes a dense 2D Fourier Neural Operator, Adam optimizer, and relative L2 loss.

    Args:
        config: Frozen TrainConfig specifying spectral modes and channel widths.
        device: Target PyTorch computation device.

    Returns:
        Tuple[nn.Module, optim.Optimizer, nn.Module]: Model, optimizer, and loss criterion.
    """
    from neuralop.models import FNO

    # Enforce dense spectral weights (factorization=None) and no normalization layers
    # (norm=None) for direct compatibility with the lightweight deployment engine.
    model = FNO(
        n_modes=config.n_modes,
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        hidden_channels=config.hidden_channels,
        factorization=None,
        norm=None,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    try:
        from neuralop.losses import LpLoss

        criterion: nn.Module = LpLoss(d=2, p=2)
    except ImportError:
        print(
            "    [!] neuralop.losses.LpLoss not found in this environment. "
            "Falling back to torch.nn.MSELoss."
        )
        criterion = nn.MSELoss()

    return model, optimizer, criterion


# =============================================================================
# 4. TRAINING & VALIDATION LOOP
# =============================================================================


def m4_training_loop(
    model: nn.Module,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> None:
    """
    Executes FNO training with epoch-level validation and restores the lowest-loss
    checkpoint stored safely in host RAM.

    Args:
        model: FNO-2D module to optimize.
        optimizer: PyTorch optimizer instance.
        criterion: Spatial operator loss function.
        train_loader: Training DataLoader.
        test_loader: Validation/test DataLoader.
        config: Frozen TrainConfig specifying epoch count.
        device: Target PyTorch computation device.
    """
    best_test_loss = float("inf")
    best_state_dict = None

    for epoch in range(config.epochs):
        # --- Training Phase ---
        model.train()
        total_loss = 0.0
        num_batches = len(train_loader)

        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        print(f"Epoch [{epoch + 1}/{config.epochs}] - Train Loss: {avg_loss:.6f}")

        # --- Validation Phase ---
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for t_inputs, t_targets in test_loader:
                t_inputs = t_inputs.to(device, non_blocking=True)
                t_targets = t_targets.to(device, non_blocking=True)

                t_outputs = model(t_inputs)
                test_loss += criterion(t_outputs, t_targets).item()

        avg_test_loss = test_loss / len(test_loader) if len(test_loader) > 0 else 0.0
        print(f"          -> Test Loss:  {avg_test_loss:.6f}")

        # Snapshot best weights in host RAM while separating tensors from neuralop metadata
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            best_state_dict = {
                k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                for k, v in model.state_dict().items()
            }

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f">>> Optimization Finished. Best validation loss restored: {best_test_loss:.6f}")


# =============================================================================
# 5. WEIGHT SERIALIZATION (ZERO-PICKLE NUMPY EXPORT)
# =============================================================================


def m5_extract_weights_to_numpy(model: nn.Module, save_path: str = "weights_real_v2.npz") -> None:
    """
    Extracts tensor weights from the trained PyTorch model into C-contiguous NumPy arrays
    and writes a compressed .npz archive with zero Pickle dependency.

    Args:
        model: Trained PyTorch model.
        save_path: Destination .npz file path.
    """
    weights_dict = {}
    for key, tensor in model.state_dict().items():
        if torch.is_tensor(tensor):
            weights_dict[key] = tensor.detach().cpu().resolve_conj().numpy().copy(order="C")

    np.savez_compressed(save_path, **weights_dict)


# =============================================================================
# 6. PIPELINE ORCHESTRATOR
# =============================================================================


def run_training_pipeline(config: TrainConfig = TrainConfig()) -> None:
    """Runs the end-to-end deterministic FNO-2D training and weight export pipeline."""
    print(">>> 0. Initializing FNO Training Pipeline...")
    set_reproducibility_seed(config.seed)
    print(f"    - Random seed fixed at: {config.seed}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"    - Hardware selected: {device}")

    print("\n>>> 1. Data Ingestion & Leak-Free Normalization...")
    train_loader, test_loader = m2_prepare_dataloaders(config)

    print("\n>>> 2. Architecture Initialization...")
    model, optimizer, criterion = m3_initialize_model_and_optimizer(config, device)

    print("\n>>> 3. Training Execution...")
    m4_training_loop(model, optimizer, criterion, train_loader, test_loader, config, device)

    print("\n>>> 4. Model Serialization (Zero-Pickle NumPy Export)...")
    m5_extract_weights_to_numpy(model, save_path=config.output_weights_path)
    print(
        f">>> PIPELINE EXECUTED SUCCESSFULLY. "
        f"Weights saved to '{config.output_weights_path}'."
    )


if __name__ == "__main__":
    run_training_pipeline()