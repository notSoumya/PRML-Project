import torch.nn as nn

class TextEncoder(nn.Module):
    def __init__(self, vocab_size=1000, embed_dim=256):
        super(TextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def forward(self, x):
        return self.embedding(x)