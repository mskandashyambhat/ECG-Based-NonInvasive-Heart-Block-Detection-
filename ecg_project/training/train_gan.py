import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from models.gan_model import ECGGenerator, ECGDiscriminator
from utils.dataset import create_data_loaders


def train_gan(
    data_dir: str,
    model_save_dir: str = "checkpoints",
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 2e-4,
    noise_dim: int = 100,
    num_leads: int = 12,
    signal_length: int = 512,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    Path(model_save_dir).mkdir(parents=True, exist_ok=True)

    try:
        label_mapping = {
            "lbbb": 1,
            "rbbb": 2,
            "av_block_1st": 3,
            "av_block_2nd": 4,
            "av_block_3rd": 5,
        }
        train_loader, _ = create_data_loaders(
            data_dir=data_dir,
            batch_size=batch_size,
            train_split=0.9,
            label_mapping=label_mapping,
        )
    except Exception as e:
        print(f"Error loading minority classes: {e}")
        print("Creating dummy dataset for GAN training...")
        dummy_data = torch.randn(100, num_leads, signal_length)
        dummy_labels = torch.zeros(100)
        dummy_dataset = TensorDataset(dummy_data, dummy_labels)
        train_loader = DataLoader(dummy_dataset, batch_size=batch_size, shuffle=True)

    generator = ECGGenerator(
        noise_dim=noise_dim, output_length=signal_length, num_leads=num_leads
    ).to(device)
    discriminator = ECGDiscriminator(
        input_length=signal_length, num_leads=num_leads
    ).to(device)

    g_optimizer = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(
        discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999)
    )

    criterion = nn.BCELoss()

    for epoch in range(epochs):
        for i, (real_data, _) in enumerate(train_loader):
            real_data = real_data.to(device)
            batch_size_actual = real_data.size(0)

            real_labels = torch.ones(batch_size_actual, 1).to(device)
            fake_labels = torch.zeros(batch_size_actual, 1).to(device)

            d_optimizer.zero_grad()

            d_real_output = discriminator(real_data)
            d_real_loss = criterion(d_real_output, real_labels)

            z = torch.randn(batch_size_actual, noise_dim).to(device)
            fake_data = generator(z)
            d_fake_output = discriminator(fake_data.detach())
            d_fake_loss = criterion(d_fake_output, fake_labels)

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_optimizer.step()

            g_optimizer.zero_grad()

            z = torch.randn(batch_size_actual, noise_dim).to(device)
            fake_data = generator(z)
            d_fake_output = discriminator(fake_data)
            g_loss = criterion(d_fake_output, real_labels)

            g_loss.backward()
            g_optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}] "
                f"D_loss: {d_loss.item():.4f}, G_loss: {g_loss.item():.4f}"
            )

    generator_path = os.path.join(model_save_dir, "gan_generator.pt")
    torch.save(generator.state_dict(), generator_path)
    print(f"Generator saved to {generator_path}")

    discriminator_path = os.path.join(model_save_dir, "gan_discriminator.pt")
    torch.save(discriminator.state_dict(), discriminator_path)
    print(f"Discriminator saved to {discriminator_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GAN for ECG augmentation")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../../dataset",
        help="Path to dataset folder",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="checkpoints",
        help="Directory to save models",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--noise_dim", type=int, default=100, help="Noise dimension")
    parser.add_argument("--num_leads", type=int, default=12, help="Number of ECG leads")
    parser.add_argument(
        "--signal_length", type=int, default=512, help="ECG signal length"
    )

    args = parser.parse_args()

    train_gan(
        data_dir=args.data_dir,
        model_save_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        noise_dim=args.noise_dim,
        num_leads=args.num_leads,
        signal_length=args.signal_length,
    )
