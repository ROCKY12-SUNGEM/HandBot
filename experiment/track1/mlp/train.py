import argparse
import random
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    DATA_PATH,
    CHECKPOINT_DIR,
    RESULT_DIR,
    MODEL_CONFIGS,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SEED,
    ANGLES,
    get_device
)

from models import (
    build_model,
    count_parameters
)


# ==============================
# 1. Random Seed
# ==============================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


# ==============================
# 2. Standardization
# ==============================

def standardize(x_train):

    # 학습 데이터만 사용
    mean = x_train.mean(
        axis=0
    )

    std = x_train.std(
        axis=0
    )

    # 0으로 나누는 문제 방지
    std = np.where(
        std < 1e-8,
        1.0,
        std
    )

    x_scaled = (
        x_train - mean
    ) / std

    return x_scaled, mean, std


# ==============================
# 3. Single Fold Training
# ==============================

def train_fold(
    dataset,
    model_type,
    test_angle,
    device,
    epochs,
    batch_size
):

    set_seed(
        SEED + test_angle
    )

    config = MODEL_CONFIGS[
        model_type
    ]

    model_name = config["name"]

    # ------------------------------
    # Dataset Loading
    # ------------------------------

    x = dataset[
        config["data_key"]
    ]

    y = dataset["y"]

    angles = dataset["angles"]

    # ------------------------------
    # Leave-One-Angle-Out
    # ------------------------------

    train_mask = (
        angles != test_angle
    )

    test_mask = (
        angles == test_angle
    )

    train_indices = np.flatnonzero(
        train_mask
    )

    test_indices = np.flatnonzero(
        test_mask
    )

    x_train = x[train_mask]

    y_train = y[train_mask]

    # ------------------------------
    # Standardization
    # ------------------------------

    x_train, mean, std = (
        standardize(x_train)
    )

    # ------------------------------
    # Tensor -> MPS Device
    # ------------------------------

    x_train = torch.tensor(
        x_train,
        dtype=torch.float32,
        device=device
    )

    y_train = torch.tensor(
        y_train,
        dtype=torch.long,
        device=device
    )

    # ------------------------------
    # Model 생성
    # ------------------------------

    model = build_model(
        model_type
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    n_samples = len(y_train)

    history = []

    train_angles = sorted(
        set(
            angles[train_mask].tolist()
        )
    )

    print("\n" + "=" * 55)

    print(f"Model       : {model_name}")

    print(f"Device      : {device}")

    print(f"Train Angles: {train_angles}")

    print(f"Test Angle  : {test_angle}")

    print(f"Train Size  : {n_samples}")

    print(f"Test Size   : {len(test_indices)}")

    print(
        f"Parameters  : "
        f"{count_parameters(model):,}"
    )

    print("=" * 55)

    # GPU 작업 완료 후 시간 측정
    if device.type == "mps":

        torch.mps.synchronize()

    start_time = time.perf_counter()

    # ==============================
    # 4. Training Loop
    # ==============================

    for epoch in range(
        1,
        epochs + 1
    ):

        model.train()

        # Mini-Batch Shuffle
        indices = torch.randperm(
            n_samples
        ).to(device)

        total_loss = torch.zeros(
            (),
            device=device
        )

        total_correct = torch.zeros(
            (),
            dtype=torch.long,
            device=device
        )

        for start in range(
            0,
            n_samples,
            batch_size
        ):

            batch_indices = indices[
                start:start + batch_size
            ]

            inputs = x_train[
                batch_indices
            ]

            targets = y_train[
                batch_indices
            ]

            # Gradient 초기화
            optimizer.zero_grad(
                set_to_none=True
            )

            # Forward
            outputs = model(
                inputs
            )

            # Loss
            loss = criterion(
                outputs,
                targets
            )

            # Backward
            loss.backward()

            # Parameter Update
            optimizer.step()

            # --------------------------
            # Epoch 통계 누적
            # --------------------------

            total_loss += (
                loss.detach()
                * len(targets)
            )

            predictions = outputs.detach().argmax(
                dim=1
            )

            total_correct += (
                predictions == targets
            ).sum()

        # ------------------------------
        # Epoch 결과
        # ------------------------------

        epoch_loss = (
            total_loss.item()
            / n_samples
        )

        epoch_accuracy = (
            total_correct.item()
            / n_samples
            * 100
        )

        history.append({
            "model": model_name,
            "test_angle": test_angle,
            "epoch": epoch,
            "train_loss": epoch_loss,
            "train_accuracy": epoch_accuracy
        })

        if (
            epoch == 1
            or epoch % 10 == 0
            or epoch == epochs
        ):

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Loss: {epoch_loss:.5f} | "
                f"Accuracy: {epoch_accuracy:.2f}%"
            )

    # ------------------------------
    # Training Time
    # ------------------------------

    if device.type == "mps":

        torch.mps.synchronize()

    training_time = (
        time.perf_counter()
        - start_time
    )

    # ------------------------------
    # Checkpoint Save
    # ------------------------------

    checkpoint = {

        "model_type": model_type,

        "model_name": model_name,

        "input_dim": config["input_dim"],

        "test_angle": test_angle,

        "epochs": epochs,

        "state_dict": {
            name: value.detach().cpu()
            for name, value
            in model.state_dict().items()
        },

        "mean": torch.tensor(
            mean,
            dtype=torch.float32
        ),

        "std": torch.tensor(
            std,
            dtype=torch.float32
        ),

        "train_indices": torch.tensor(
            train_indices,
            dtype=torch.long
        ),

        "test_indices": torch.tensor(
            test_indices,
            dtype=torch.long
        ),

        "class_names": dataset[
            "class_names"
        ].tolist(),

        "training_time": training_time,

        "device": str(device)
    }

    checkpoint_path = (
        CHECKPOINT_DIR
        / str(device)
        / model_type
        / f"fold_{test_angle}.pt"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        checkpoint,
        checkpoint_path
    )

    print(
        f"\nTraining Time: "
        f"{training_time:.2f} sec"
    )

    print(
        f"Checkpoint: "
        f"{checkpoint_path.name}"
    )

    summary = {
        "model": model_name,
        "device": str(device),
        "test_angle": test_angle,
        "train_samples": int(n_samples),
        "test_samples": len(test_indices),
        "parameters": count_parameters(model),
        "epochs": epochs,
        "final_train_loss": epoch_loss,
        "final_train_accuracy": epoch_accuracy,
        "training_time_sec": training_time
    }

    return history, summary


# ==============================
# 5. Main
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=[
            "auto",
            "mps",
            "cpu"
        ],
        default="auto"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(
            MODEL_CONFIGS.keys()
        ),
        default=list(
            MODEL_CONFIGS.keys()
        )
    )

    parser.add_argument(
        "--angles",
        nargs="+",
        type=int,
        choices=ANGLES,
        default=ANGLES
    )

    args = parser.parse_args()

    if args.epochs < 1:

        parser.error(
            "epochs must be positive"
        )

    if args.batch_size < 1:

        parser.error(
            "batch-size must be positive"
        )

    device = get_device(
        args.device
    )

    result_dir = (
        RESULT_DIR / str(device)
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===== Training Config =====")

    print(
        "PyTorch Version:",
        torch.__version__
    )

    print(
        "MPS Available:",
        torch.backends.mps.is_available()
    )

    print(
        "Selected Device:",
        device
    )

    print("Epochs:", args.epochs)

    print("Batch Size:", args.batch_size)

    print(
        "Learning Rate:",
        LEARNING_RATE
    )

    print(
        "Models:",
        args.models
    )

    print(
        "Test Angles:",
        args.angles
    )

    # ------------------------------
    # Dataset Load
    # ------------------------------

    dataset = np.load(
        DATA_PATH,
        allow_pickle=False
    )

    all_history = []

    all_summary = []

    experiment_start = time.perf_counter()

    # ------------------------------
    # Model별 Fold 학습
    # ------------------------------

    for model_type in args.models:

        for test_angle in args.angles:

            history, summary = train_fold(
                dataset=dataset,
                model_type=model_type,
                test_angle=test_angle,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size
            )

            all_history.extend(
                history
            )

            all_summary.append(
                summary
            )

    dataset.close()

    # ------------------------------
    # 학습 이력 저장
    # ------------------------------

    history_df = pd.DataFrame(
        all_history
    )

    history_df.to_csv(
        result_dir / "training_history.csv",
        index=False
    )

    summary_df = pd.DataFrame(
        all_summary
    )

    summary_df.to_csv(
        result_dir / "training_summary.csv",
        index=False
    )

    # ------------------------------
    # 최종 결과
    # ------------------------------

    elapsed = (
        time.perf_counter()
        - experiment_start
    )

    print(
        "\n===== Training Summary ====="
    )

    print(
        summary_df.round(4).to_string(
            index=False
        )
    )

    print(
        f"\nTotal Training Runs: "
        f"{len(all_summary)}"
    )

    print(
        f"Total Elapsed: "
        f"{elapsed:.2f} sec"
    )

    print(
        f"Saved: {result_dir}"
    )


if __name__ == "__main__":

    main()