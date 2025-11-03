import torch, torch.optim as optim
from torch.utils.data import DataLoader

def train_ilcm(model, loader, epochs=20, lr=3e-4, device="cuda"):
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    for ep in range(1, epochs+1):
        model.train(); total=0; n=0
        for batch in loader:
            for k in batch: batch[k] = batch[k].to(device)
            loss, log = model(batch, use_labels_if_available=True)  # you *have* i in your synthetic data
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()*batch["x"].size(0); n += batch["x"].size(0)
        print(f"epoch {ep:03d} | train loss {total/n:.3f} | {log}")
    return model
