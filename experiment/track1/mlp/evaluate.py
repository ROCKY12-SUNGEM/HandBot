import argparse
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch

from config import (
    BASE_DIR,
    DATA_PATH,
    CHECKPOINT_DIR,
    RESULT_DIR,
    MODEL_CONFIGS,
    ANGLES,
    get_device
)

from models import build_model


# ==============================
# 1. Synchronization
# ==============================

def synchronize(device):

    if device.type == "mps":

        torch.mps.synchronize()


# ==============================
# 2. Inference Benchmark
# ==============================

def benchmark_inference(
    model,
    sample,
    device,
    repeats=100
):

    model.eval()

    times = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(20):

            model(sample).argmax(dim=1)

        synchronize(device)

        # Inference Time
        for _ in range(repeats):

            synchronize(device)

            start = time.perf_counter()

            model(sample).argmax(dim=1)

            synchronize(device)

            elapsed = (
                time.perf_counter() - start
            )

            times.append(
                elapsed * 1000
            )

    return np.mean(times)


# ==============================
# 3. Classification Metrics
# ==============================

def classification_metrics(
    expected,
    predicted,
    gestures
):

    precisions = []
    recalls = []
    f1_scores = []

    records = []

    for gesture in gestures:

        tp = np.sum(
            (expected == gesture)
            & (predicted == gesture)
        )

        fp = np.sum(
            (expected != gesture)
            & (predicted == gesture)
        )

        fn = np.sum(
            (expected == gesture)
            & (predicted != gesture)
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)

            if precision + recall > 0
            else 0.0
        )

        precisions.append(precision)

        recalls.append(recall)

        f1_scores.append(f1)

        records.append({
            "gesture": gesture,
            "precision": precision * 100,
            "recall": recall * 100,
            "f1_score": f1 * 100,
            "support": int(
                np.sum(expected == gesture)
            )
        })

    return {
        "Precision": (
            np.mean(precisions) * 100
        ),
        "Recall": (
            np.mean(recalls) * 100
        ),
        "F1": (
            np.mean(f1_scores) * 100
        ),
        "per_class": pd.DataFrame(records)
    }


# ==============================
# 4. Confusion Matrix
# ==============================

def save_confusion_matrix(
    expected,
    predicted,
    gestures,
    model_name,
    output_dir
):

    prediction_labels = list(gestures) + [
        "None",
        "NO_HAND"
    ]

    matrix = pd.crosstab(
        pd.Series(expected),
        pd.Series(predicted)
    ).reindex(
        index=gestures,
        columns=prediction_labels,
        fill_value=0
    )

    matrix.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    values = matrix.to_numpy()

    image = ax.imshow(
        values,
        cmap="Blues"
    )

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            count = values[i, j]

            color = (
                "white"
                if count > values.max() / 2
                else "black"
            )

            ax.text(
                j,
                i,
                str(count),
                ha="center",
                va="center",
                color=color
            )

    ax.set_xticks(
        range(len(prediction_labels)),
        prediction_labels,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(len(gestures)),
        gestures
    )

    ax.set_xlabel("Predicted Gesture")

    ax.set_ylabel("Actual Gesture")

    ax.set_title(
        f"{model_name} Confusion Matrix"
    )

    fig.colorbar(
        image,
        ax=ax
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=180
    )

    plt.close(fig)


# ==============================
# 5. Model Evaluation
# ==============================

def evaluate_model(
    dataset,
    metadata,
    model_type,
    checkpoint_device,
    inference_device,
    result_dir
):

    config = MODEL_CONFIGS[
        model_type
    ]

    model_name = config["name"]

    output_dir = (
        result_dir / model_type
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    x = dataset[
        config["data_key"]
    ]

    y = dataset["y"]

    angles = dataset["angles"]

    gestures = dataset[
        "class_names"
    ].tolist()

    # 모든 유효 프레임의 OOF 예측값
    oof_predictions = np.full(
        len(y),
        -1,
        dtype=np.int64
    )

    oof_confidence = np.full(
        len(y),
        np.nan
    )

    inference_times = []

    training_times = []

    fold_records = []

    print("\n" + "=" * 50)

    print(f"Evaluating: {model_name}")

    print("=" * 50)

    # ==============================
    # 6. Fold별 평가
    # ==============================

    for test_angle in ANGLES:

        checkpoint_path = (
            CHECKPOINT_DIR
            / checkpoint_device
            / model_type
            / f"fold_{test_angle}.pt"
        )

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                checkpoint_path
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        mean = checkpoint[
            "mean"
        ].numpy()

        std = checkpoint[
            "std"
        ].numpy()

        train_indices = checkpoint[
            "train_indices"
        ].numpy()

        test_indices = checkpoint[
            "test_indices"
        ].numpy()

        # ------------------------------
        # 데이터 분할 검증
        # ------------------------------

        expected_test_indices = (
            np.flatnonzero(
                angles == test_angle
            )
        )

        expected_train_indices = (
            np.flatnonzero(
                angles != test_angle
            )
        )

        if not np.array_equal(
            np.sort(test_indices),
            expected_test_indices
        ):

            raise RuntimeError(
                "Invalid test indices"
            )

        if not np.array_equal(
            np.sort(train_indices),
            expected_train_indices
        ):

            raise RuntimeError(
                "Invalid train indices"
            )

        if np.intersect1d(
            train_indices,
            test_indices
        ).size:

            raise RuntimeError(
                "Data leakage detected"
            )

        if np.any(
            oof_predictions[test_indices] != -1
        ):

            raise RuntimeError(
                "Duplicate test predictions"
            )

        # ------------------------------
        # Test Dataset
        # ------------------------------

        x_test = x[test_indices]

        y_test = y[test_indices]

        # 학습 데이터의 mean과 std 사용
        x_test = (
            x_test - mean
        ) / std

        x_test = torch.tensor(
            x_test,
            dtype=torch.float32,
            device=inference_device
        )

        # ------------------------------
        # 모델 로딩
        # ------------------------------

        model = build_model(
            model_type
        )

        model.load_state_dict(
            checkpoint["state_dict"]
        )

        model.to(inference_device)

        model.eval()

        # ------------------------------
        # Prediction
        # ------------------------------

        with torch.inference_mode():

            logits = model(
                x_test
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, predictions = (
                probabilities.max(dim=1)
            )

        predictions = (
            predictions.cpu().numpy()
        )

        confidence = (
            confidence.cpu().numpy()
        )

        oof_predictions[test_indices] = (
            predictions
        )

        oof_confidence[test_indices] = (
            confidence
        )

        # ------------------------------
        # Fold Accuracy
        # ------------------------------

        fold_accuracy = (
            np.mean(
                predictions == y_test
            ) * 100
        )

        inference_ms = benchmark_inference(
            model=model,
            sample=x_test[:1],
            device=inference_device
        )

        inference_times.append(
            inference_ms
        )

        training_times.append(
            checkpoint["training_time"]
        )

        fold_records.append({
            "model": model_name,
            "test_angle": test_angle,
            "samples": len(y_test),
            "accuracy": fold_accuracy,
            "inference_ms": inference_ms
        })

        print(
            f"Angle {test_angle:2d}° | "
            f"Samples: {len(y_test):3d} | "
            f"Accuracy: {fold_accuracy:6.2f}% | "
            f"Inference: {inference_ms:.4f} ms"
        )

    # 모든 유효 프레임이 평가됐는지 확인
    if np.any(oof_predictions == -1):

        raise RuntimeError(
            "Missing OOF predictions"
        )

    # ==============================
    # 7. 전체 772개 프레임 복원
    # ==============================

    result = metadata.copy()

    indices = result[
        "dataset_index"
    ].to_numpy(dtype=int)

    valid_mask = (
        indices >= 0
    )

    expected_labels = result[
        "gesture"
    ].to_numpy()

    # 기본 예측: None
    predicted_labels = np.full(
        len(result),
        "None",
        dtype=object
    )

    # 손 미검출
    no_hand_mask = (
        result["status"].to_numpy()
        == "NO_HAND"
    )

    predicted_labels[no_hand_mask] = (
        "NO_HAND"
    )

    # MLP 예측값 복원
    predicted_labels[valid_mask] = [

        gestures[pred]

        for pred in oof_predictions[
            indices[valid_mask]
        ]
    ]

    # Confidence 복원
    confidence_values = np.full(
        len(result),
        np.nan
    )

    confidence_values[valid_mask] = (
        oof_confidence[
            indices[valid_mask]
        ]
    )

    result["predicted"] = (
        predicted_labels
    )

    result["confidence"] = (
        confidence_values
    )

    result["correct"] = (
        expected_labels
        == predicted_labels
    )

    result["model"] = model_name

    result.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    # ==============================
    # 8. 최종 평가
    # ==============================

    accuracy = (
        result["correct"].mean()
        * 100
    )

    valid_accuracy = (
        result.loc[
            valid_mask,
            "correct"
        ].mean() * 100
    )

    hard = result[
        result["rotation"] >= 45
    ]

    hard_accuracy = (
        hard["correct"].mean()
        * 100
    )

    no_hand_count = int(
        np.sum(
            predicted_labels == "NO_HAND"
        )
    )

    none_count = int(
        np.sum(
            predicted_labels == "None"
        )
    )

    wrong_gesture_count = int(
        np.sum(
            np.isin(
                predicted_labels,
                gestures
            )
            & (
                expected_labels
                != predicted_labels
            )
        )
    )

    metrics = classification_metrics(
        expected_labels,
        predicted_labels,
        gestures
    )

    # ------------------------------
    # 제스처별 결과 저장
    # ------------------------------

    metrics["per_class"].to_csv(
        output_dir / "classification_report.csv",
        index=False
    )

    # ------------------------------
    # Fold 결과 저장
    # ------------------------------

    fold_df = pd.DataFrame(
        fold_records
    )

    fold_df.to_csv(
        output_dir / "fold_accuracy.csv",
        index=False
    )

    # ------------------------------
    # 각도별 Accuracy
    # ------------------------------

    angle_accuracy = (
        result.groupby("rotation")[
            "correct"
        ].mean() * 100
    )

    angle_accuracy.to_csv(
        output_dir / "angle_accuracy.csv"
    )

    # ------------------------------
    # Gesture / Rotation Accuracy
    # ------------------------------

    heatmap = (
        result.pivot_table(
            index="gesture",
            columns="rotation",
            values="correct",
            aggfunc="mean"
        ) * 100
    ).reindex(
        index=gestures,
        columns=ANGLES
    )

    heatmap.to_csv(
        output_dir / "gesture_accuracy.csv"
    )

    save_confusion_matrix(
        expected=expected_labels,
        predicted=predicted_labels,
        gestures=gestures,
        model_name=model_name,
        output_dir=output_dir
    )

    summary = {

        "Model": model_name,

        "Samples": len(result),

        "Accuracy": accuracy,

        "Valid_Accuracy": valid_accuracy,

        "Hard_Accuracy": hard_accuracy,

        "Precision": metrics["Precision"],

        "Recall": metrics["Recall"],

        "F1": metrics["F1"],

        "Wrong_Gesture": wrong_gesture_count,

        "None": none_count,

        "NO_HAND": no_hand_count,

        "Inference_ms": np.mean(
            inference_times
        ),

        "Training_sec": np.sum(
            training_times
        ),

        "ILoveYou_60": heatmap.loc[
            "ILoveYou", 60
        ],

        "ILoveYou_90": heatmap.loc[
            "ILoveYou", 90
        ]
    }

    return summary, heatmap, result


# ==============================
# 9. Heatmap Comparison
# ==============================

def plot_heatmaps(
    heatmaps,
    result_dir,
    show=False
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 10),
        constrained_layout=True
    )

    image = None

    for ax, (name, matrix) in zip(
        axes.flat,
        heatmaps.items()
    ):

        values = matrix.to_numpy()

        image = ax.imshow(
            values,
            cmap="RdYlGn",
            vmin=0,
            vmax=100,
            aspect="auto"
        )

        ax.set_title(name)

        ax.set_xticks(
            range(len(ANGLES)),
            ANGLES
        )

        ax.set_yticks(
            range(len(matrix.index)),
            matrix.index
        )

        ax.set_xlabel(
            "Rotation (deg)"
        )

        for i in range(
            values.shape[0]
        ):

            for j in range(
                values.shape[1]
            ):

                value = values[i, j]

                color = (
                    "white"
                    if value < 20 or value > 85
                    else "black"
                )

                ax.text(
                    j,
                    i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color=color
                )

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Accuracy (%)"
    )

    fig.suptitle(
        "MLP Feature Comparison"
    )

    fig.savefig(
        result_dir / "mlp_accuracy_heatmaps.png",
        dpi=180
    )

    if show:

        plt.show()

    plt.close(fig)


# ==============================
# 10. Main
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["mps", "cpu"],
        default="mps"
    )

    parser.add_argument(
        "--inference-device",
        choices=["auto", "mps", "cpu"],
        default="cpu"
    )

    parser.add_argument(
        "--show",
        action="store_true"
    )

    args = parser.parse_args()

    inference_device = get_device(
        args.inference_device
    )

    result_dir = (
        RESULT_DIR
        / args.device
        / "evaluation"
        / str(inference_device)
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = np.load(
        DATA_PATH,
        allow_pickle=False
    )

    metadata = pd.read_csv(
        BASE_DIR / "data" / "metadata.csv",
        keep_default_na=False
    )

    summaries = []

    heatmaps = {}

    predictions = metadata.copy()

    print("\n===== Evaluation Config =====")

    print(
        "Training Device:",
        args.device
    )

    print(
        "Inference Device:",
        inference_device
    )

    for model_type in MODEL_CONFIGS:

        summary, heatmap, result = (
            evaluate_model(
                dataset=dataset,
                metadata=metadata,
                model_type=model_type,
                checkpoint_device=args.device,
                inference_device=inference_device,
                result_dir=result_dir
            )
        )

        summaries.append(summary)

        heatmaps[
            summary["Model"]
        ] = heatmap

        predictions[
            summary["Model"]
        ] = result["predicted"]

    dataset.close()

    summary_df = pd.DataFrame(
        summaries
    )

    summary_df.to_csv(
        result_dir / "evaluation_summary.csv",
        index=False
    )

    predictions.to_csv(
        result_dir / "all_predictions.csv",
        index=False
    )

    plot_heatmaps(
        heatmaps=heatmaps,
        result_dir=result_dir,
        show=args.show
    )

    print(
        "\n===== MLP Evaluation Result ====="
    )

    print(
        summary_df.round(4).to_string(
            index=False
        )
    )

    print(
        f"\nSaved: {result_dir}"
    )


if __name__ == "__main__":

    main()