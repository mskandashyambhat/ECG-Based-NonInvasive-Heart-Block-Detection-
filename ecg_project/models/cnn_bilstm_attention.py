import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        assert (
            hidden_size % num_heads == 0
        ), "hidden_size must be divisible by num_heads"

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.fc_out = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
        batch_size = query.shape[0]

        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        energy = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim**0.5)
        attention = torch.softmax(energy, dim=-1)
        attention = self.dropout(attention)

        out = torch.matmul(attention, V)
        out = out.transpose(1, 2).contiguous()
        out = out.view(batch_size, -1, self.hidden_size)
        out = self.fc_out(out)

        return out


class CNNBiLSTMAttention(nn.Module):
    def __init__(
        self,
        input_channels: int = 12,
        num_classes: int = 6,
        lstm_hidden: int = 64,
        dropout: float = 0.5,
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=input_channels, out_channels=32, kernel_size=5, padding=2
        )
        self.bn1 = nn.BatchNorm1d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(
            in_channels=32, out_channels=64, kernel_size=5, padding=2
        )
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.bilstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )

        self.attention = MultiHeadAttention(
            hidden_size=lstm_hidden * 2, num_heads=4
        )

        self.fc1 = nn.Linear(lstm_hidden * 2, 128)
        self.dropout_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = x.transpose(1, 2)
        lstm_out, _ = self.bilstm(x)

        attention_out = self.attention(lstm_out, lstm_out, lstm_out)
        x = attention_out[:, -1, :]

        x = self.fc1(x)
        x = self.dropout_fc(x)
        x = self.fc2(x)
        x = torch.softmax(x, dim=1)

        return x
