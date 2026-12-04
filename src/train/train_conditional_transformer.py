import math
import random
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models.conditional_transformer import ConditionalProteinTransformer, null_label

# Set the device to GPU if available, otherwise use CPU
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Device: {DEVICE}")


###########################
### 0. HYPERPARAMETERS ####
###########################
parser = argparse.ArgumentParser()
parser.add_argument("--learning-rate", type=float, default=1e-3)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--label-dropout", type=float, default=0.1)
parser.add_argument("--num-epochs", type=int, default=45)
parser.add_argument("--d-model", type=int, default=128)
parser.add_argument("--num-heads", type=int, default=4)
parser.add_argument("--num-layers", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)          # Random seed, so runs can be reproduced and repeated
parser.add_argument("--save-dir", type=str, default="trained_models/trained_cond_transformer_models")
args = parser.parse_args()

# Fix the random seed
seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Model size, change if needed
d_model = args.d_model
num_heads = args.num_heads
num_layers = args.num_layers
# Feed-forward hidden size
d_ff = 4 * d_model
dropout = args.dropout
label_dropout = args.label_dropout

# Training
batch_size = 64
learning_rate = args.learning_rate
num_epochs = args.num_epochs
max_len = 129


#####################
### 1. LOAD DATA ####
#####################
train_data = ProteinDataset("data/train.csv")
val_data = ProteinDataset("data/val.csv")

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

vocab_size = train_data.vocab_size  # 23 = 3 special tokens + 20 amino acids
PAD = train_data.vocab["<PAD>"]
BOS = train_data.vocab["<BOS>"]
EOS = train_data.vocab["<EOS>"]


###############
### 2. LOSS ###
###############

# cross entropy + skipping padding
criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

###################
### 3. SAMPLING ###
###################

@torch.no_grad()
def sample(model, batch_size=10, temperature=1.0, max_len=max_len, label=0):
    model.eval()
    token_ids = torch.full((batch_size, 1), BOS, dtype=torch.long, device=DEVICE)
    labels = torch.full((batch_size,), label, dtype=torch.long, device=DEVICE)

    # Generate tokens one by one until we reach max_len or all sequences have generated an <EOS>
    for t in range(max_len - 1):
        logits = model(token_ids, labels)
        logits_t = logits[:, -1:] / temperature
        forbidden = torch.tensor([PAD, BOS], device=DEVICE).view(1, 1, -1).expand(batch_size, 1, -1)
        logits_t.scatter_(index=forbidden, dim=2, value=-math.inf)
        p_wt = torch.distributions.Categorical(logits=logits_t)
        tokens_t = p_wt.sample()
        token_ids = torch.cat([token_ids, tokens_t], dim=1)

        # Stop generating if all sequences have generated an <EOS> token
        if (token_ids == EOS).any(dim=1).all():
            break

    # Cut each sequence at its first <EOS> and turn ids into amino-acid letters
    sequences = []
    for seq in token_ids.cpu():
        eos_positions = (seq == EOS).nonzero()
        if len(eos_positions) > 0:
            seq = seq[: eos_positions[0, 0]]
        sequences.append(train_data.decode(seq))
    return sequences


###################
### 4. TRAINING ###
###################

if __name__ == "__main__":
    model = ConditionalProteinTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        dropout=dropout,
        max_seq_len=max_len,
    )
    model = model.to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Use AdamW optimizer for training
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Create a directory to save the trained model and its checkpoints
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_name = f"d{d_model}_h{num_heads}_l{num_layers}_lr{learning_rate}_drop{dropout}_labeldrop{label_dropout}_e{num_epochs}_s{seed}"
    checkpoint_file = save_dir / f"{model_name}.pth"

    # Lists to store training and validation losses for plotting
    train_losses, val_losses, val_losses_uncond = [], [], []
    best_val_loss = float("inf")

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{num_epochs}")

        for step, (x, x_shifted, y, length) in enumerate(pbar):
            x, x_shifted, y = x.to(DEVICE), x_shifted.to(DEVICE), y.to(DEVICE)

            # Replace some labels with the null label, so the network also learns unconditional generation
            drop = torch.rand(y.size(0), device=DEVICE) < label_dropout
            labels = y.clone()
            labels[drop] = null_label

            # Forward through the model
            optimiser.zero_grad()
            logits = model(x, labels)

            # CrossEntropyLoss expects logits of shape (batch_size, num_classes, seq_len)
            loss = criterion(logits.transpose(1, 2), x_shifted)

            # Backward and optimize
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item()

            if step % 20 == 0:
                pbar.set_postfix(loss=f"{loss.item():.3f}")

        train_losses.append(epoch_loss / len(train_loader))

        # Validate
        model.eval()
        val_loss = 0.0
        val_loss_uncond = 0.0

        with torch.no_grad():
            for x, x_shifted, y, length in val_loader:
                x, x_shifted, y = x.to(DEVICE), x_shifted.to(DEVICE), y.to(DEVICE)
                # Compute the conditional loss
                val_loss += criterion(model(x, y).transpose(1, 2), x_shifted).item()

                # Compute the unconditional loss for comparison
                null_labels = torch.full_like(y, null_label)
                val_loss_uncond += criterion(model(x, null_labels).transpose(1, 2), x_shifted).item()
        
        val_losses.append(val_loss / len(val_loader))
        val_losses_uncond.append(val_loss_uncond / len(val_loader))

        print(f"Epoch {epoch+1}: train loss {train_losses[-1]:.4f}, "
              f"val loss {val_losses[-1]:.4f} (uncond {val_losses_uncond[-1]:.4f}), "
              f"val perplexity {math.exp(val_losses[-1]):.2f}")

        # Save checkpoint
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            
            # Save the model state dict, config, label dropout, epoch, and validation loss to a checkpoint file
            torch.save({"state_dict": model.state_dict(),
                        "config": {
                            "vocab_size": vocab_size,
                            "d_model": d_model,
                            "n_heads": num_heads,
                            "d_ff": d_ff,
                            "num_layers": num_layers,
                            "dropout": dropout,
                            "max_seq_len": max_len,
                            },
                        "label_dropout": label_dropout,
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                    }, checkpoint_file)

        # Print what the model generates right now
        print("  sample:", sample(model, batch_size=1)[0][:60], "...")

    # Loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Training loss")
    plt.plot(val_losses, label="Validation loss")
    plt.plot(val_losses_uncond, label="Validation loss (unconditional)")
    
    plt.xlabel("Epoch")
    plt.ylabel("Negative log-likelihood per token")
    plt.title(
        "Classifier-free Transformer training and validation loss\n"
        f"learning rate={learning_rate}, dropout={dropout}, label_dropout={label_dropout}\n"
        f"epochs={num_epochs}, d_model={d_model}, heads={num_heads}, layers={num_layers}, seed={seed}"
    )
    
    plt.legend()
    plt.grid(True)
    plt.savefig(save_dir / f"{model_name}_loss_curve.png")

    pd.DataFrame({
        "epoch": range(1, num_epochs + 1),
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_loss_uncond": val_losses_uncond,
    }).to_csv(save_dir / f"{model_name}_losses.csv", index=False)