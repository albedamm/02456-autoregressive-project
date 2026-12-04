import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models.classifier import (
    ProteinClassifier,
    initialize_classifier,
    position_targets,
)

model_path = Path("trained_models/trained_classifier_models/d384_h12_l4_cf128_lr0.001_drop0.2_e60_s0.pth")
class_head_features = 128
class_head_dropout = 0.2

parser = argparse.ArgumentParser()
parser.add_argument("--sequence-csv", type=Path, required=True)
args = parser.parse_args()

batch_size = 64

# Use the training data for sequence encoding and family names.
train_data = ProteinDataset("data/train.csv")
family_names = {index: name for name, index in train_data.fam_to_idx.items()}

# Load the sequences from the csv file. The csv must contain "sequence" and "target_family" columns
with args.sequence_csv.open(newline="") as sequence_file:
    reader = csv.DictReader(sequence_file)
    if not {"sequence", "target_family"}.issubset(reader.fieldnames or ()):
        raise ValueError(f"{args.sequence_csv} must contain sequence and target_family columns")
    sequences = list(reader)
if not sequences:
    raise ValueError(f"No sequences found in {args.sequence_csv}")

target_labels = []
valid_indices = []
valid_sequences = []
# List of  sequences and their corresponding target families, empty sequences are skipped
for index, row in enumerate(sequences):
    target = int(row["target_family"])
    target_labels.append(target)

    sequence = row["sequence"]
    if not sequence:
        continue
    valid_indices.append(index)
    valid_sequences.append(sequence)

if valid_sequences:
    encoded_sequences = torch.stack([train_data.encode(sequence) for sequence in valid_sequences])
else:
    encoded_sequences = torch.empty((0, train_data.max_length), dtype=torch.long)

# Create a DataLoader for the generated sequences and their corresponding target families.
generated_data = TensorDataset(encoded_sequences, torch.tensor([target_labels[index] for index in valid_indices], dtype=torch.long),)
generated_loader = DataLoader(generated_data, batch_size=batch_size, shuffle=False)

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@torch.no_grad()
def main():
    # Add target families to results for csv result files later, empty sequences will have an empty predicted family
    results = [(family_names[target], "") for target in target_labels]
    if valid_indices:
        # Build the classifier and load the trained weights.
        body, lm_head, class_head, _ = initialize_classifier(
            map_location=DEVICE,
            class_head_features=class_head_features,
            class_head_dropout=class_head_dropout,
        )
        classifier = ProteinClassifier(body, lm_head, class_head)
        classifier.load_state_dict(
            torch.load(model_path, map_location=DEVICE, weights_only=True)
        )
        classifier.to(DEVICE).eval()

        prediction_offset = 0
        # iterating over the generated data
        for x, y in generated_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            # Get target positions
            target = position_targets(x, y, train_data.vocab)
            # Predict the protein family for each sequence in the batch
            logits = classifier(x)
            valid_positions = target != IGNORE_INDEX
            # average the logits over its valid positions, then take the highest-scoring family
            mean_logits = (logits * valid_positions.unsqueeze(-1)).sum(dim=1)
            mean_logits /= valid_positions.sum(dim=1, keepdim=True)
            protein_predictions = mean_logits.argmax(dim=-1)
            batch_indices = valid_indices[prediction_offset:prediction_offset + len(protein_predictions)]
           # Update the results with the predicted families
            for index, predicted in zip(batch_indices, protein_predictions):
                results[index] = (
                    results[index][0],
                    family_names[int(predicted)],
                )
            prediction_offset += len(protein_predictions)

    if args.sequence_csv.parent.name == "cfg_sequences":
        eval_type = "cfg_eval"
    else:
        eval_type = "cg_eval"

    # Create output directory and save the prediction results to a csv file
    eval_dir = Path("results/eval/eval_generated_sequences") / eval_type
    output_path = eval_dir / args.sequence_csv.name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("target_family", "predicted_family"))
        writer.writerows(results)

    print(f"Saved {len(results)} rows to {output_path}")
    # Extract model name
    model = eval_dir.name.split("_", 1)[0]
    # Initialize counters
    overall_count = 0
    overall_correct = 0
    family_summary = {}
    guidance_summary = {}
    # Get the saved predictions
    for prediction_path in eval_dir.glob("family[0-9]*.csv"):
        setting = prediction_path.stem.split("_")[-1]
        # Get the guidance parameter and strength from the filename
        if setting.startswith("lam"):
            guidance_parameter, guidance_strength = "lam", setting[3:]
        elif setting.startswith("w"):
            guidance_parameter, guidance_strength = "w", setting[1:]

        with prediction_path.open(newline="") as predictions_file:
            for row in csv.DictReader(predictions_file):
                # Get the target and predicted families from the row
                target_family = row["target_family"]
                predicted_family = row["predicted_family"]
                # Empty sequences are saved but not included in accuracy calculations
                if not predicted_family:
                    continue
                # Update the overall accuracy counts
                correct = target_family == predicted_family
                overall_count += 1
                overall_correct += correct
                # Update the per-family accuracy counts
                family_counts = family_summary.setdefault(target_family, [0, 0])
                family_counts[0] += 1
                family_counts[1] += correct
                # Update the per-guidance strength accuracy counts
                strength_counts = guidance_summary.setdefault(
                    (guidance_parameter, guidance_strength), [0, 0]
                )
                strength_counts[0] += 1
                strength_counts[1] += correct

    # Save overall model accuracy
    with (eval_dir / "overall_accuracy.csv").open("w", newline="") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(("model", "sequences", "correct", "accuracy"))
        if overall_count:
            writer.writerow((model, overall_count, overall_correct, overall_correct / overall_count))
    # Save per-family accuracy
    with (eval_dir / "family_accuracy.csv").open("w", newline="") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(("model", "target_family", "sequences", "correct", "accuracy"))
        for family, (count, correct) in sorted(family_summary.items()):
            writer.writerow((model, family, count, correct, correct / count))
    # Save per-guidance strength accuracy
    with (eval_dir / "guidance_strength_accuracy.csv").open("w", newline="") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(("model", "guidance_parameter", "guidance_strength", "sequences", "correct", "accuracy"))
        for (parameter, strength), (count, correct) in sorted(guidance_summary.items()):
            writer.writerow((model, parameter, strength, count, correct, correct / count))

if __name__ == "__main__":
    main()
