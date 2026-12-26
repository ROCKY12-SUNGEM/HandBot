from pathlib import Path

import torch


# ==============================
# 1. Directory
# ==============================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "dataset.npz"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULT_DIR = BASE_DIR / "results"


# ==============================
# 2. Model Config
# ==============================

MODEL_CONFIGS = {
    "2d": {
        "name": "MLP-2D",
        "input_dim": 42,
        "data_key": "X_2d"
    },

    "3d": {
        "name": "MLP-3D",
        "input_dim": 63,
        "data_key": "X_3d"
    },

    "geometric": {
        "name": "MLP-Geometric",
        "input_dim": 17,
        "data_key": "X_geometric"
    },

    "combined": {
        "name": "MLP-Combined",
        "input_dim": 55,
        "data_key": "X_combined"
    }
}

N_CLASSES = 7

HIDDEN_DIMS = [128, 64, 32]

DROPOUT = 0.2


# ==============================
# 3. Training Config
# ==============================

EPOCHS = 100

BATCH_SIZE = 32

LEARNING_RATE = 0.001

WEIGHT_DECAY = 1e-4

SEED = 42

ANGLES = [0, 30, 45, 60, 90]


# ==============================
# 4. Device Config
# ==============================

def get_device(requested="auto"):

    if requested == "mps":

        if not torch.backends.mps.is_available():

            raise RuntimeError(
                "MPS is not available."
            )

        return torch.device("mps")

    if requested == "cpu":

        return torch.device("cpu")

    if torch.backends.mps.is_available():

        return torch.device("mps")

    return torch.device("cpu")