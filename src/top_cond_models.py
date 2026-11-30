import glob
import pandas as pd

# Folder where all your .csv files are
folder = "/dtu/blackhole/10/168784/02456-autoregressive-project/trained_models/trained_cond_transformer_models_hid"

results = []

for file in glob.glob(folder + "/*.csv"):
    data = pd.read_csv(file)
    best_loss = data["val_loss"].min()
    results.append((best_loss, file))

# Sort so the lowest loss comes first
results.sort()

print("Top 5 models:")
for loss, file in results[:5]:
    print(file, loss)