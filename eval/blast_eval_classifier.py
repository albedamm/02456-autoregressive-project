#!.venv/bin/python

# code and argument based on the manual to do BLAST+ (from NCBI) here:
# https://www.ncbi.nlm.nih.gov/books/NBK279690/

# imports
import argparse
import subprocess
import re
from pathlib import Path
import pandas as pd

# initialize some values 
e_val = "1e-3" # e-value to drop less significant hits
threads = 4

### command-line options ###
parser = argparse.ArgumentParser()
parser.add_argument("--train-csv", type=str, default="data/train.csv")
parser.add_argument("--seq-csv", type=str, required=True)
parser.add_argument("--lam", type=float, default=None)
parser.add_argument("--out-dir", type=str, default="results/blast")
parser.add_argument("--db", type=str, default="results/blast/db/train")
parser.add_argument("--n", type=int, default=50) #number of sequences to evaluate
parser.add_argument("--skip-db", action="store_true") # reuse database (after running once)
args = parser.parse_args()

### Helper function to write fasta ###
def write_fasta(df, out_path, name_fn, seq_col="sequence"):

    # define the output path and make if not already there
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # write the sequences to fasta file unless very short
    n = 0 # initialize count
    with open(out_path, "w") as f:
        for i, row in df.iterrows():
            # get the sequence, strip whitespace and convert to upper case
            seq = str(row[seq_col]).strip().upper()
            # skip very short sequences as they error in BLAST
            if len(seq) < 10:
                continue
            # write the fasta entry: >name\nsequence\n
            f.write(f">{name_fn(i, row)}\n{seq}\n")
            n += 1 # and up the count
    print(f"Wrote {n} sequences to {out_path}")
    return n


### Build reference database from training data ###
# ref: from section "Building a BLAST database with your (local) sequences"
# use makeblastdb -in train_labelled.fasta -dbtype prot -out train_db

def build_database(train_csv, db):

    # load the training data for database
    train = pd.read_csv(train_csv)

    # define family column name
    family_col = "family"

    # map the family names to indices to map what is used in training
    families = sorted(train[family_col].astype(str).unique()) # sort
    fam_to_idx = {name: i for i, name in enumerate(families)} #map family name to index 

    # the family index is added to the sequence name, so the hits report their families
    fasta_name = Path(db).parent / "train_labelled.fasta"
    write_fasta(df=train,
                out_path=fasta_name,
                name_fn=lambda i, row: f"train{i}|fam{fam_to_idx[str(row[family_col])]}" # label following format for sseqid
    )

    # call the makeblastdb command to build the database
    # -dbtype prot cause we're searching for amino acids
    subprocess.run(["makeblastdb",
                    "-in", str(fasta_name),
                    "-dbtype", "prot",
                    "-out", str(db)],
                    check=True)
    
    return fam_to_idx


### Collect the generated sequences into one query FASTA ###
def collect_generated(seq_csv, top_n, out_fasta, lam = None):

    # read the generated sequences CSV, and take n (all if n = 50)
    df = pd.read_csv(seq_csv).head(top_n)

    # error handling if lamda is not in the data
    if "lam" not in df.columns:
        df["lam"] = lam

    # write the sequences to a fasta, including the target family and lambda
    write_fasta(df = df,
                out_path = out_fasta,
                name_fn = lambda i, row: f"seq{i}|fam{row['target_family']}|lam{row['lam']}") # label following format for sseqid
    return df


### Run blastp ###
# again from NCBI manual
# now section: "BLAST+ features" and by typing "blastp -help" in terminal

# define the columns we want from blast with -outfmt 6 (section: "Display BLAST search results with custom output format")
blast_cols = "qseqid sseqid pident length evalue bitscore".split()

# function to run the blast against the db we created
def run_blast(query_fasta, db, out_tsv):
    subprocess.run(["blastp",
                    "-query", query_fasta, # the query fasta file
                    "-db", db, # the database we made
                    "-outfmt", "6 " + " ".join(blast_cols), # the columns we wanted from blast
                    "-max_target_seqs", "50", # maximum number of target sequences to report
                    "-evalue", e_val, # seeting an e value to filter away less significant hits
                    "-num_threads", str(threads), # number of threads to use
                    "-out", str(out_tsv)], check=True) # output file

### Score the hits ###
def score_hits(tsv_path, generated_df, out_dir):

    # read the blast hits
    hits_df = pd.read_csv(tsv_path, sep="\t", names=blast_cols)
    # and sort by bitscore (and drop duplicates)
    top = hits_df.sort_values("bitscore", ascending=False).drop_duplicates("qseqid").copy()

    # then retrieve info from the query names
    q = top["qseqid"].str.split("|", expand=True) # split the name on "|"
    top["target_family"] = q[1].str[3:].astype(int) # the family
    top["lam"] = q[2].str[3:].astype(float) # the lambda (or w ) value

    # and get the family of the hit from ssedid
    top["hit_family"] = top["sseqid"].str.split("|").str[1].str[3:].astype(int)

    # check if the predicted family align eith the target family
    top["correct"] = top["hit_family"] == top["target_family"]

    # sequences with no hits are in generated_df but is not in the top hits, so count the sent ones
    n_sent = (generated_df.groupby(["target_family", "lam"]).size().rename("n_generated"))
    
    # make a summary with scores per family and guidance strength:
    summary = (top.groupby(["target_family", "lam"])
               .agg(n_with_hit=("correct", "size"), #sequences that got a hit
                    success_rate=("correct", "mean"), #fraction correct
                    mean_pident=("pident", "mean"), #how similar are they to the training sequence
                    mean_evalue=("evalue", "mean"), # e value
                    mean_align_len=("length", "mean") #how much of the sequneces are aligned
                    )
                  .join(n_sent)) # add ngenerated grouped on family and lamda

    # calculate the no hit rates
    summary["no_hit_rate"] = 1 - summary["n_with_hit"] / summary["n_generated"]

    # make the output directory if it doenst already exist
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # and write the top hits and summary to csv fules
    top.to_csv(out_dir / "blast_top_hits.csv", index=False)
    summary.to_csv(out_dir / "blast_summary.csv")

    print(f"\nResults saved in {out_dir}/blast_top_hits.csv and {out_dir}/blast_summary.csv")
    return top, summary


### Run the main "pipeline"
if __name__ == "__main__": 

    # define the output directory
    out_dir = Path(args.out_dir)
    # and make it if it doesnt exist already
    out_dir.mkdir(parents = True, exist_ok = True)

    # build the database if it has not been built yet
    if not args.skip_db:
        build_database(args.train_csv, args.db)

    # write the csvs into a fasta blast can use
    query_fasta = out_dir / "generated.fasta"
    generated_df = collect_generated(seq_csv = args.seq_csv,
                                     top_n = args.n,
                                     out_fasta = query_fasta,
                                     lam = args.lam)

    # define the output file
    tsv = out_dir / "blast_hits.tsv"

    # and run blast
    run_blast(query_fasta = query_fasta,
              db = args.db,
              out_tsv = tsv)

    # then score the hits and print a summary
    score_hits(tsv_path = tsv,
               generated_df = generated_df,
               out_dir = out_dir)