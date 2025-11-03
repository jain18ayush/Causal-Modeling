import torch 
from torch.utils.data import Dataset

class TextPairEmbedDataset(Dataset):
    def __init__(self, X, Xp, I):
        self.X = torch.from_numpy(X).float()
        self.Xp = torch.from_numpy(Xp).float()
        self.I = torch.from_numpy(I).long()
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        return {"x": self.X[idx], "xp": self.Xp[idx], "i": self.I[idx]}
