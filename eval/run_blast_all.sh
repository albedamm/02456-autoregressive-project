#!/bin/bash

# script for running blast_eval_classifier.py on every generated-sequence CSV

# how to run: bash eval/run_blast_all.sh 50 # for 50 sequences in each file

# error handling: failing commands and undefined variables
set -eu

### SOME DEFINITIONS - change here
N="${1:-50}" # sequences per CSV
SEQ_DIR="results/sequences/classifier_sequences" # input folder
OUT_ROOT="results/blast/classifier" # output folder

SCRIPT="eval/blast_eval_classifier.py" # DONT CHANGE

# extract lambda from folder name: for easier tracking
get_lam() { echo "$1" | sed -E 's/.*_(w|lam|lambda)//'; }

echo "### Running BLAST evaluation with $N sequences ###"
echo "Input folder:  $SEQ_DIR"
echo "Output folder: $OUT_ROOT"
echo

mkdir -p "$OUT_ROOT"

#################################
### Build the BLAST database ###
#################################

# construct a database from the training sequences - only runs for the first sequence CSV, then the rest will use that database
FIRST_CSV=$(ls "$SEQ_DIR"/*.csv | head -1)
FIRST_NAME=$(basename "$FIRST_CSV" .csv) # strips folder and '.csv'

echo "### Building database (using $FIRST_NAME) ###"
uv run python "$SCRIPT" \
    --seq-csv "$FIRST_CSV" \
    --lam "$(get_lam "$FIRST_NAME")" \
    --n "$N" \
    --out-dir "$OUT_ROOT/$FIRST_NAME"
echo

####################################
### Loop over the rest of CSVs ###
####################################

# loop over csv (not the first one)
for f in "$SEQ_DIR"/*.csv; do
    name=$(basename "$f" .csv)

    # skip the one already done while building the database
    [ "$name" = "$FIRST_NAME" ] && continue

    # run with the skip-db argument - rest is the same
    echo "### $name ###"
    uv run python "$SCRIPT" \
        --seq-csv "$f" \
        --lam "$(get_lam "$name")" \
        --n "$N" \
        --out-dir "$OUT_ROOT/$name" \
        --skip-db # dont build database again
    echo

done

############################################
### Collect every summary into one table ###
############################################

echo "### Collecting summaries ###"

OUT_ROOT="$OUT_ROOT" uv run python - <<'PYTHON'

# import libraries
import os
import re
from pathlib import Path
import pandas as pd

# define the output root folder
out_root = Path(os.environ["OUT_ROOT"])

frames = []

# iterate through every blast_summary.csv file in the output folder
for f in sorted(out_root.glob("*/blast_summary.csv")):

    # load csv and save the folder name as that run (has lambda and target family)
    df = pd.read_csv(f)
    df["run"] = f.parent.name

    # find the guidance strength from the folder name
    m = re.search(r"_(?:w|lam|lambda)([\d.]+)$", f.parent.name)
    if m:
        df["guidance"] = float(m.group(1))
    else: # fall back to the CSV column
        df["guidance"] = df["lam"]

    # save this dataframe to the list of frames
    frames.append(df)

# error handling
if not frames:
    raise SystemExit(f"No blast_summary.csv files for {out_root}!")

# collect all dataframes into one, sort by target family and guidance strength
allsum = pd.concat(frames, ignore_index=True)
allsum = allsum.sort_values(["target_family", "guidance"])

# and save to csv in the output folder
out_file = out_root / "all_summaries.csv"
allsum.to_csv(out_file, index=False)

print(f"\nCombined table saved to {out_file}")
PYTHON

echo
echo "DONE. Use the plot function on: $OUT_ROOT/all_summaries.csv"