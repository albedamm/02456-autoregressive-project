import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models.conditional_transformer import ConditionalProteinTransformer, null_label

# Paths to test data and chosen model
data_path = Path("data/test.csv")
model_path = "trained_models/trained_cond_transformer_models/d384_h12_l4_lr0.001_drop0.2_labeldrop0.2_e60_s0.pth"
results_path = Path("results/eval/test_cfg_results.csv")

# Hyperparameter settings
batch_size = 64

# Load data
test_data = ProteinDataset(data_path)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

# Define the loss criterion, ignore BOS, EOS, and PAD
criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

@torch.no_grad()
# Function to score the model on the test dataset
def score(model, loader, device):
    test_loss = 0.0
    test_loss_uncond = 0.0
    for x, x_shifted, y, length in loader:
        x, x_shifted, y = x.to(device), x_shifted.to(device), y.to(device)
        # Compute the conditional loss
        test_loss += criterion(model(x, y).transpose(1, 2), x_shifted).item()
        # Compute the unconditional loss
        null_labels = torch.full_like(y, null_label)
        test_loss_uncond += criterion(model(x, null_labels).transpose(1, 2), x_shifted).item()

    return test_loss / len(loader), test_loss_uncond / len(loader), len(loader.dataset)


def main():
    checkpoint = Path(model_path)
    # Load the saved checkpoint
    saved_checkpoint = torch.load(checkpoint, map_location=device, weights_only=True)
    # Initialize the model using the saved configuration
    model = ConditionalProteinTransformer(**saved_checkpoint["config"])
    # Load the trained model weights
    model.load_state_dict(saved_checkpoint["state_dict"])
    model.to(device).eval()
    print(f"checkpoint: {checkpoint}")
    # Evaluate the model on the test dataset
    loss, loss_uncond, n_seq = score(model, test_loader, device)
    perplexity = math.exp(loss)
    perplexity_uncond = math.exp(loss_uncond)
    print(f"Sequences: {n_seq}")
    print(f"Conditional loss: {loss:.4f}")
    print(f"Conditional perplexity: {perplexity:.4f}")
    print(f"Unconditional loss: {loss_uncond:.4f}")
    print(f"Unconditional perplexity: {perplexity_uncond:.4f}")

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="") as results_file:
        writer = csv.writer(results_file)
        writer.writerow(("checkpoint", "sequences", "loss", "perplexity", "loss_uncond", "perplexity_uncond"))
        writer.writerow((checkpoint, n_seq, loss, perplexity, loss_uncond, perplexity_uncond))

    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
