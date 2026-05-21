import torch.nn as nn
from models.cnn_encoder import CNNEncoder
from models.text_encoder import TextEncoder

class VQAModel(nn.Module):
    def __init__(self, vocab_size, num_answers):
        super().__init__()
        self.cnn = CNNEncoder()
        self.text = TextEncoder(vocab_size)

        self.fc = nn.Linear(2048 + 512, 512)
        self.classifier = nn.Linear(512, num_answers)

    def forward(self, image, question):
        img_feat = self.cnn(image)
        text_feat = self.text(question)

        combined = torch.cat((img_feat, text_feat), dim=1)
        x = self.fc(combined)
        output = self.classifier(x)

        return output