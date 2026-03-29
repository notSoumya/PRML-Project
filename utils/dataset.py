import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os

class VQADataset(Dataset):
    def __init__(self, image_dir, questions_path, annotations_path, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        
        with open(questions_path, 'r') as f:
            self.questions = json.load(f)['questions']
        
        with open(annotations_path, 'r') as f:
            self.annotations = json.load(f)['annotations']
        
        self.qid_to_answer = {
            ann['question_id']: ann['multiple_choice_answer']
            for ann in self.annotations
        }

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        q = self.questions[idx]
        image_id = q['image_id']
        question = q['question']
        answer = self.qid_to_answer[q['question_id']]

        image_path = os.path.join(
            self.image_dir,
            f"COCO_train2014_{str(image_id).zfill(12)}.jpg"
        )

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, question, answer