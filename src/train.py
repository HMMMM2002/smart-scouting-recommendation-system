import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from config import (
    FEATURE_COLS,
    LATENT_DIM,
    HIDDEN_DIM,
    MODEL_PATH,
    EMBEDDING_TABLE_PATH,
    EMBEDDING_NPY_PATH,
    EPOCHS,
    PATIENCE,
    LEARNING_RATE
)

from data_loader import load_local_features
from autoencoder import PlayerAutoEncoder

LATENT_DIM = 6
HIDDEN_DIM = 16

FEATURE_COLS = [
    'shots_p90', 'xg_p90', 'key_passes_p90', 'pass_accuracy',
    'carries_p90', 'dribble_success_rate', 'interceptions_p90',
    'duel_win_rate', 'recoveries_p90', 'mean_x', 'mean_y', 'activity_spread'
]


def prepare_dataloaders(df, batch_size=64, val_ratio=0.2):
    features = df[FEATURE_COLS].values.astype(np.float32)
    tensor_x = torch.tensor(features)

    dataset = TensorDataset(tensor_x, tensor_x)

    total_size = len(dataset)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, tensor_x


def train_autoencoder(
    model,
    train_loader,
    val_loader,
    epochs=30,
    lr=1e-3,
    device="cpu"
):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []
    patience_counter = 0

    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * x_batch.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        model.eval()
        running_val_loss = 0.0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
                running_val_loss += loss.item() * x_batch.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {epoch_train_loss:.6f} | "
            f"Val Loss: {epoch_val_loss:.6f}"
        )

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0

            torch.save(model.state_dict(), MODEL_PATH)

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break

    return train_losses, val_losses


def generate_embeddings(model, tensor_x, device="cpu"):
    model.to(device)
    model.eval()

    with torch.no_grad():
        x = tensor_x.to(device)
        embeddings = model.encoder(x).cpu().numpy()

    return embeddings


def save_embedding_artifacts(df, embeddings, latent_dim):
    os.makedirs("artifacts/embeddings", exist_ok=True)

    np.save(f"artifacts/embeddings/player_embeddings_{latent_dim}d.npy", embeddings)

    embedding_df = df[['player_key', 'player_name', 'position_group']].copy()

    for i in range(embeddings.shape[1]):
        embedding_df[f'embedding_{i+1}'] = embeddings[:, i]

    embedding_df.to_parquet(
        f"artifacts/embeddings/player_embedding_table_{latent_dim}d.parquet",
        index=False
    )

    print(f"✅ Saved embeddings to artifacts/embeddings/ ({latent_dim}d)")


def main():
    df = load_local_features()
    print("✅ Data loaded:", df.shape)

    train_loader, val_loader, tensor_x = prepare_dataloaders(df)

    input_dim = len(FEATURE_COLS)
    model = PlayerAutoEncoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_losses, val_losses = train_autoencoder(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        device=device
    )

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    embeddings = generate_embeddings(model, tensor_x, device=device)
    print("Embedding shape:", embeddings.shape)

    save_embedding_artifacts(df, embeddings, LATENT_DIM)

    print("✅ Training complete.")


if __name__ == "__main__":
    main()