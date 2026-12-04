import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.dummy import DummyClassifier
from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models.classifier import ProteinClassifier, initialize_classifier, position_targets

# Set these to the classifier configuration selected using validation results.
model_path = Path("trained_models/trained_classifier_models/d384_h12_l4_cf128_lr0.001_drop0.2_e60_s0.pth")

# Set based on the tuning of the classifier
class_head_features = 128
class_head_dropout = 0.2

# Paths to output files
output_path = Path("results/eval/test_classifier_predictions.csv")
results_path = Path("results/eval/test_classifier_results.csv")    # test loss and accuracies
dummy_results_path = Path("results/eval/test_dummy_classifier_results.csv")    # test loss and accuracies
position_path = Path("results/eval/test_classifier_position_accuracy.csv")  # accuracy per residue position

batch_size = 64

# Load data
# Training data is used for the dummy classifier for comparison
train_data = ProteinDataset("data/train.csv")
test_data = ProteinDataset("data/test.csv")
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

# Same loss as in training
criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@torch.no_grad()
def main():
    # Dummy classifier for comparison
    # Predicts the most frequent family in the training set
    dummy_classifier = DummyClassifier(strategy="most_frequent")
    # Fit the dummy classifier on the training data
    dummy_classifier.fit([[0]] * len(train_data), train_data.labels.numpy())
    # Get predictions for the test data using the dummy classifier
    dummy_predictions = torch.as_tensor(
        dummy_classifier.predict([[0]] * len(test_data))
    )
    # Calculate the accuracy of the dummy classifier on the test data
    dummy_correct = dummy_predictions == test_data.labels
    dummy_accuracy = dummy_correct.float().mean().item()
    positions = torch.arange(test_data.max_length).unsqueeze(0)
    valid_residues = (positions > 0) & (
        positions <= torch.tensor(test_data.lengths).unsqueeze(1)
    )
    dummy_position_correct = (
        valid_residues & dummy_correct.unsqueeze(1)
    ).sum(dim=0)
    print(f"Dummy classifier test protein accuracy {dummy_accuracy:.4f}")

    # Build the classifier: frozen transformer + class head.
    # initialize_classifier also loads the transformer weights, so loading it afterwards gives the exact trained model
    body, lm_head, class_head, _ = initialize_classifier(
        map_location=DEVICE,
        class_head_features=class_head_features,
        class_head_dropout=class_head_dropout,
    )
    classifier = ProteinClassifier(body, lm_head, class_head)
    # Load the selected model checkpoint
    classifier.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    # Set the model to evaluation mode
    classifier.to(DEVICE).eval()

    # Get the mapping from family indices to names for output
    family_names = {index: name for name, index in test_data.fam_to_idx.items()}
    results = []

    ### Test (no gradients, dropout off)
    test_loss = 0.0
    test_correct = 0
    test_token_count = 0
    protein_correct = 0
    # Per-position counts, to see where along the sequence the classifier is wrong
    position_correct = torch.zeros(test_data.max_length)
    position_count = torch.zeros(test_data.max_length)
    # iterating over the test data:
    for x, x_shifted, y, length in test_loader:
        # define test datasets (using y since it's classification)
        x, y = x.to(DEVICE), y.to(DEVICE)
        # Same targets as in the train loop
        target = position_targets(x, y, test_data.vocab)
        # Same procedure as in the validation loop, but now for the test data
        logits = classifier(x)
        # test loss and accuracy are calculated
        test_loss += criterion(logits.transpose(1, 2), target).item()
        valid_positions = target != IGNORE_INDEX
        predictions = logits.argmax(dim=-1)
        test_correct += (
            (predictions == target) & valid_positions
        ).sum().item()
        test_token_count += valid_positions.sum().item()
        position_correct += ((predictions == target) & valid_positions).sum(dim=0).cpu()
        position_count += valid_positions.sum(dim=0).cpu()

        # Extra for the test set, one prediction per protein
        # average the logits over its valid positions, then take the highest-scoring family
        mean_logits = (logits * valid_positions.unsqueeze(-1)).sum(dim=1)
        mean_logits /= valid_positions.sum(dim=1, keepdim=True)
        protein_predictions = mean_logits.argmax(dim=-1)
        protein_correct += (protein_predictions == y).sum().item()
        # Save the true and predicted families for each protein in the test set
        results.extend(
            (family_names[int(actual)], family_names[int(predicted)])
            for actual, predicted in zip(y, protein_predictions)
        )

    # Test loss and accuracy, averaged
    test_loss = test_loss / len(test_loader)
    test_accuracy = test_correct / test_token_count
    protein_accuracy = protein_correct / len(results)

    print(f"checkpoint: {model_path}")
    print(f"test loss {test_loss:.4f}, "
          f"test amino-acid accuracy {test_accuracy:.4f}, "
          f"test protein accuracy {protein_accuracy:.4f} ({protein_correct}/{len(results)})")

    # save predctions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("true_family", "predicted_family"))
        writer.writerows(results)

    print(f"Saved {len(results)} predictions to {output_path}")

    # Save the test loss and accuracies
    with results_path.open("w", newline="") as results_file:
        writer = csv.writer(results_file)
        writer.writerow(("checkpoint", "proteins", "loss", "amino_acid_accuracy", "protein_accuracy"))
        writer.writerow((model_path, len(results), test_loss, test_accuracy, protein_accuracy))
    print(f"Saved test loss and accuracies to {results_path}")

    # Save the dummy classifier results for comparison
    with dummy_results_path.open("w", newline="") as dummy_results_file:
        writer = csv.writer(dummy_results_file)
        writer.writerow(("proteins", "dummy_protein_accuracy"))
        writer.writerow((len(results), dummy_accuracy))
    print(f"Saved test loss and accuracies to {results_path}")

    # Average accuracy at each residue position
    with position_path.open("w", newline="") as position_file:
        writer = csv.writer(position_file, lineterminator="\n")
        writer.writerow(("position", "residues", "accuracy", "dummy_accuracy"))
        for p in range(1, test_data.max_length):
            if position_count[p] > 0:
                # Include the predictions of the dummy classifier for comparison
                writer.writerow((
                    p,
                    int(position_count[p]),
                    (position_correct[p] / position_count[p]).item(),
                    (dummy_position_correct[p] / position_count[p]).item(),
                ))
    print(f"Saved per-position accuracy to {position_path}")


if __name__ == "__main__":
    main()
