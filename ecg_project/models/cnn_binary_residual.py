import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=padding
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1), nn.BatchNorm1d(out_channels)
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        return self.relu(out)


class BinaryCNNResidual(nn.Module):
    def __init__(
        self, input_channels: int = 12, num_residual_blocks: int = 2, dropout: float = 0.5
    ):
        super().__init__()

        self.conv_input = nn.Conv1d(
            in_channels=input_channels, out_channels=32, kernel_size=5, padding=2
        )
        self.bn_input = nn.BatchNorm1d(32)
        self.relu = nn.ReLU(inplace=True)

        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(32, 32) for _ in range(num_residual_blocks)]
        )

        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv1 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)

        self.residual_blocks2 = nn.Sequential(
            *[ResidualBlock(64, 64) for _ in range(num_residual_blocks)]
        )

        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)

        self.residual_blocks3 = nn.Sequential(
            *[ResidualBlock(128, 128) for _ in range(num_residual_blocks)]
        )

        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn_input(self.conv_input(x)))
        x = self.residual_blocks(x)
        x = self.pool1(x)

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.residual_blocks2(x)
        x = self.pool2(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.residual_blocks3(x)
        x = self.pool3(x)

        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.sigmoid(x)

        return x
