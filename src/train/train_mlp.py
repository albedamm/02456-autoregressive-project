from torch.utils.data import DataLoader
from protgen.data import ProteinDataset
import torch.nn.functional as F
import protgen.models.mlp as mlp
import torch.optim as optim
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product
import pandas as pd


# Load the training and validation datasets
train_data = ProteinDataset("data/train.csv")
val_data = ProteinDataset("data/val.csv")

# Handling the data with a DataLoader to create batches and shuffle the data
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)


# Function to translate the sequences into context windows and targets for the MLP model
def create_context_windows(x, x_shifted, length, k=3):

    # Add padding two tokens to the left of the beginning of the sequence
    # Allows the model to learn the first amino acids in the sequence
    x_pad = F.pad(x, (k - 1, 0), value=0)

    # Empty context and target lists of tensors
    contexts, targets = [], []

    # Loop through the length of the embedded amino acids
    for i in range(length + 1):
        context = x_pad[i:i+k]

        # Target index is i, because we added padding
        target = x_shifted[i]

        contexts.append(context)
        targets.append(target)

    return torch.stack(contexts), torch.stack(targets)


# Handling of the batch of data to create context windows and targets for the MLP model
def prepare_batch(batch, k=3):
    x_batch, x_shifted_batch, y_batch, length_batch = batch

    # Initialize empty lists to store all contexts and targets
    all_contexts = []
    all_targets = []

    # Loop through each sequence in the batch and create context windows and targets
    for x, x_shifted, length in zip(x_batch, x_shifted_batch, length_batch):
        contexts, targets = create_context_windows(x, x_shifted, length, k)

        all_contexts.append(contexts)
        all_targets.append(targets)

    # Concatenate all contexts and targets into single tensors
    all_contexts = torch.cat(all_contexts, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    return all_contexts, all_targets


# Defining the fixed parameters for the MLP model
k = 3
embedding_dim = 16
num_output = 23
num_epochs = 250

# Hyperparameter tuning for the MLP model
learning_rates = [0.1]
hidden_neurons = [128]

# Generate all hyperparameter combinations
configurations = list(product(learning_rates, hidden_neurons))

# Directory to save the model and results in
save_dir = Path("trained_models/trained_mlp_models")
save_dir.mkdir(parents=True, exist_ok=True)

# Store results from each model
results = []

# Loop through each hyperparameter configuration and train the MLP model
for learning_rate, num_hidden in configurations:
    print(f"\nTraining model: lr={learning_rate}, hidden={num_hidden}")

    # Initialize the MLP model with the specified parameters for each configuration
    model = mlp.ProteinMLP(
        num_features=k * embedding_dim,
        num_hidden=num_hidden,
        num_output=num_output,
        embedding_dim=embedding_dim
    )

    # Define the optimizer and loss function for training
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()

    # Define the model name and checkpoint path before training
    model_name = f"mlp_emb{embedding_dim}_h{num_hidden}_lr{learning_rate}_e{num_epochs}"
    checkpoint_file = save_dir / f"{model_name}.pth"

    # Initialize lists to store training and validation losses
    train_losses = []
    val_losses = []

    # Track the best validation loss so far
    best_val_loss = float("inf")

    for epoch in range(num_epochs):

        # Set the model to training mode
        model.train()

        # Resetting the cumulative loss for the epoch
        epoch_loss = 0.0

        # Loop through each batch in the training data
        for batch in train_loader:

            # Prepare the batch by creating context windows and targets
            contexts, targets = prepare_batch(batch, k=k)

            # Reset the gradients for the optimizer
            optimizer.zero_grad()

            # Forward pass through the model to get predictions
            output = model(contexts)

            # Compute the loss between the model's predictions and the true targets
            loss = criterion(output, targets)

            # Backward pass to compute gradients
            loss.backward()

            # Update the model parameters
            optimizer.step()

            # Add the loss for this batch to the cumulative epoch loss
            epoch_loss += loss.item()

        # Append the average loss for this epoch to the losses list
        train_losses.append(epoch_loss / len(train_loader))


        # Set the model to evaluation mode
        model.eval()

        # Set a variable to accumulate the validation loss for this epoch
        val_loss = 0.0

        # Disable gradient computation
        with torch.no_grad():

            # Iterate through each batch in the validation data
            for batch in val_loader:

                # Prepare the batch by creating context windows and targets
                contexts, targets = prepare_batch(batch, k=k)

                # Forward pass through the model to get predictions
                output = model(contexts)

                # Compute the loss for this batch and add it to the cumulative validation loss
                loss = criterion(output, targets)
                val_loss += loss.item()

        # Append the average validation loss for this epoch
        val_losses.append(val_loss / len(val_loader))

        # Print the training and validation losses every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}/{num_epochs}: "
                f"Train loss = {train_losses[-1]:.4f}, "
                f"Val loss = {val_losses[-1]:.4f}"
            )

        # Save checkpoint whenever the validation loss improves
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]

            # Overwrite the previous checkpoint with the new best weights
            torch.save(model.state_dict(), checkpoint_file)


    # Find the epoch corresponding to the saved checkpoint
    best_epoch = val_losses.index(min(val_losses)) + 1

    print(
        f"\nBest model saved at epoch {best_epoch} "
        f"with validation loss = {best_val_loss:.4f}"
    )

    # Plotting the training and validation loss curves
    plt.figure(figsize=(10, 5))

    epochs = range(1, num_epochs + 1)

    plt.plot(epochs, train_losses, label="Training loss")
    plt.plot(epochs, val_losses, label="Validation loss")

    # Add a vertical line indicating the saved checkpoint
    plt.axvline(
        best_epoch,
        color="grey",
        linestyle="--",
        label=f"Saved checkpoint (epoch {best_epoch})"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Negative log-likelihood per token")

    plt.title(
        "MLP training and validation loss\n"
        f"learning rate={learning_rate}, epochs={num_epochs}\n"
        f"context size={k}, embedding dim={embedding_dim}, hidden={num_hidden}"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_loss_curve.png")
    plt.close()


    # Save training and validation losses for every epoch to a CSV file
    pd.DataFrame({
        "epoch": range(1, num_epochs + 1),
        "train_loss": train_losses,
        "val_loss": val_losses,
    }).to_csv(save_dir / f"{model_name}_losses.csv", index=False)


    # Store the results for this model configuration
    results.append({
        "learning_rate": learning_rate,
        "hidden_neurons": num_hidden,
        "epochs": num_epochs,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch
    })


# Convert the results into a DataFrame
results_df = pd.DataFrame(results)

# Sort models by best validation loss instead of final validation loss
results_df = results_df.sort_values("best_val_loss")

# Save results to CSV
results_df.to_csv(save_dir / "hyperparameter_results.csv", index=False)

print("\nHyperparameter tuning results:")
print(results_df.to_string(index=False))

# Print the best configuration based on the best validation loss
print("\nBest configuration based on lowest validation loss:")
print(results_df.iloc[0])