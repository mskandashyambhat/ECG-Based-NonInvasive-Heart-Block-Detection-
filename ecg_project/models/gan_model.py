import torch
import torch.nn as nn


class ECGGenerator(nn.Module):
    def __init__(
        self, noise_dim: int = 100, output_length: int = 512, num_leads: int = 12
    ):
        super().__init__()

        self.noise_dim = noise_dim
        self.output_length = output_length

        self.fc1 = nn.Linear(noise_dim, 256 * 4)
        self.bn1 = nn.BatchNorm1d(256 * 4)
        self.relu1 = nn.ReLU()

        self.conv_transpose1 = nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()

        self.conv_transpose2 = nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(64)
        self.relu3 = nn.ReLU()

        self.conv_transpose3 = nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm1d(32)
        self.relu4 = nn.ReLU()

        self.conv_transpose4 = nn.ConvTranspose1d(32, num_leads, kernel_size=4, stride=2, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc1(z)
        x = self.relu1(self.bn1(x))
        x = x.view(-1, 256, 4)

        x = self.conv_transpose1(x)
        x = self.relu2(self.bn2(x))

        x = self.conv_transpose2(x)
        x = self.relu3(self.bn3(x))

        x = self.conv_transpose3(x)
        x = self.relu4(self.bn4(x))

        x = self.conv_transpose4(x)
        x = self.tanh(x)

        if x.shape[2] > self.output_length:
            x = x[:, :, : self.output_length]
        elif x.shape[2] < self.output_length:
            pad_size = self.output_length - x.shape[2]
            x = torch.nn.functional.pad(x, (0, pad_size))

        return x


class ECGDiscriminator(nn.Module):
    def __init__(self, input_length: int = 512, num_leads: int = 12):
        super().__init__()

        self.conv1 = nn.Conv1d(num_leads, 32, kernel_size=4, stride=2, padding=1)
        self.relu1 = nn.LeakyReLU(0.2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.LeakyReLU(0.2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.relu3 = nn.LeakyReLU(0.2)

        self.conv4 = nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm1d(256)
        self.relu4 = nn.LeakyReLU(0.2)

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)

        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.sigmoid(x)

        return x
