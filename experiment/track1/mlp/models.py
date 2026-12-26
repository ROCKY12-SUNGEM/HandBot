import torch
import torch.nn as nn

from config import (
    N_CLASSES,
    DROPOUT,
    MODEL_CONFIGS
)


# 1. MLP 모델
class GestureMLP(nn.Module):

    def __init__(
        self,
        input_dim,
        num_classes=N_CLASSES,
        dropout=DROPOUT
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

        self.initialize_weights()

    def initialize_weights(self):

        linear_layers = [
            layer
            for layer in self.network
            if isinstance(layer, nn.Linear)
        ]

        for layer in linear_layers[:-1]:

            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu"
            )

            nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(
            linear_layers[-1].weight
        )

        nn.init.zeros_(
            linear_layers[-1].bias
        )

    def forward(self, x):

        return self.network(x)


# 2. 모델 생성
def build_model(model_type):

    config = MODEL_CONFIGS[model_type]

    return GestureMLP(
        input_dim=config["input_dim"]
    )


# 3. 학습 파라미터 개수
def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# 4. 모델 테스트
if __name__ == "__main__":

    print("===== Model Summary =====")

    for model_type, config in MODEL_CONFIGS.items():

        model = build_model(model_type)

        x = torch.randn(
            32,
            config["input_dim"]
        )

        output = model(x)

        print(f"\nModel: {config['name']}")
        print(f"Input Shape: {x.shape}")
        print(f"Output Shape: {output.shape}")
        print(f"Parameters: {count_parameters(model):,}")