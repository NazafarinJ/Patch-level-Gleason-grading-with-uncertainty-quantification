import numpy as np
import torch
import torch.nn as nn
import torchvision
from pathlib import Path
from train import build_model
from dataset import get_dataloaders
from results_io import save_results

T = 30                                   # number of MC dropout passes
DROPOUT_P = 0.2                     # dropout probability
WEIGHTS = Path("checkpoints_dropout/resnet18_seed0.pt")     # Max's saved model 
SMALL = None                              # 200 = quick laptop test will set to None for the real run


def enable_dropout_only(model):
    model.eval()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()


device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_model(num_classes=4, dropout=DROPOUT_P)
if WEIGHTS.exists():
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
else:
    print("No weights found: using an untrained model (testing only)")
model.to(device)
enable_dropout_only(model)

test_loader = get_dataloaders(batch_size=32, small=SMALL)["test"]

all_logits, names, labels = [], [], []
with torch.no_grad():
    for t in range(T):
        run_logits = []
        for images, y, batch_names in test_loader:
            run_logits.append(model(images.to(device)).cpu())
            if t == 0:
                labels.extend(y.tolist())
                names.extend(batch_names)
        all_logits.append(torch.cat(run_logits))
        print(f"pass {t + 1}/{T} done")

logits = torch.stack(all_logits)                 # [T, N, 4]
samples = torch.softmax(logits, dim=2).numpy()   # probabilities, [T, N, 4]

Path("results").mkdir(exist_ok=True)
np.save("results/mc_dropout_logits.npy", logits.numpy())
save_results("results/mc_dropout.csv", names, np.array(labels), samples.mean(0), samples=samples)
print("Saved, samples shape:", samples.shape)