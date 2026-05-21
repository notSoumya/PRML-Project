import torch.nn as nn
import torchvision.models as models
from utils.dataset import VQADataset
from models.cnn_encoder import CNNEncoder
from models.text_encoder import TextEncoder
from utils.clip_model import clip_classify
from utils.object_detector import detect_objects_with_boxes
from utils.scene_reasoning import get_relationships

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
from collections import Counter

#  DATASET 
dataset = VQADataset("data/custom_data.json", "data/images")

# ANSWER MAPPING 
answers = [item[2] for item in dataset]
unique_answers = list(set(answers))

answer_to_idx = {ans: i for i, ans in enumerate(unique_answers)}
idx_to_answer = {i: ans for ans, i in answer_to_idx.items()}

# ANSWER DISTRIBUTION 
answer_counts = Counter(answers)

plt.figure(figsize=(8,5))
plt.bar(answer_counts.keys(), answer_counts.values())
plt.xticks(rotation=45)
plt.title("Answer Distribution")
plt.xlabel("Answers")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# VOCAB 
vocab = {
    "what":0, "is":1, "in":2, "the":3, "image":4,
    "there":5, "a":6, "an":7,
    "animal":8, "dog":9, "cat":10,
    "person":11, "vehicle":12, "food":13,
    "car":14, "train":15, "pizza":16,
    "giraffe":17, "zebra":18, "tiger":19
}
vocab["<UNK>"] = len(vocab)

def encode_question(question):
    tokens = question.lower().replace("?", "").split()
    indices = [vocab.get(word, vocab["<UNK>"]) for word in tokens]
    return torch.tensor(indices)

#  MODELS 
cnn = CNNEncoder()
text_encoder = TextEncoder(vocab_size=1000, embed_dim=256)
classifier = nn.Linear(768, len(unique_answers))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    list(cnn.parameters()) +
    list(text_encoder.parameters()) +
    list(classifier.parameters()),
    lr=0.001
)

# TRAINING 
epochs = 10
train_losses = []

for epoch in range(epochs):
    total_loss = 0

    for image, question, answer in dataset:
        label = torch.tensor([answer_to_idx[answer]])

        image = image.unsqueeze(0)
        img_features = cnn(image)

        q_tensor = encode_question(question).unsqueeze(0)
        text_features = text_encoder(q_tensor)
        text_features = text_features.mean(dim=1)

        combined = torch.cat((img_features, text_features), dim=1)
        output = classifier(combined)

        loss = criterion(output, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataset)
    train_losses.append(avg_loss)

    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

# ---------------- TRAINING LOSS GRAPH ----------------
plt.figure()
plt.plot(train_losses, marker='o')
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.show()

# ---------------- FINAL SYSTEM ----------------
print("\n--- FINAL MULTIMODAL AI SYSTEM ---")

image_name = input("Enter image name: ").strip()
question = input("Enter question: ").strip()

image_path = f"data/images/{image_name}"
q = question.lower()

# ---------------- LOAD IMAGE ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

image = Image.open(image_path).convert("RGB")
image = transform(image)
image_input = image.unsqueeze(0)

# ---------------- OBJECT DETECTION ----------------
objects = detect_objects_with_boxes(image_path)
detected_objects = [obj["name"] for obj in objects]

print("Detected Objects:", detected_objects)

relationships = get_relationships(objects)
print("Relationships:", relationships)

# ---------------- CLIP ----------------
labels = [
    "giraffe", "zebra", "person", "bicycle", "airplane",
    "train", "cake", "pizza", "clock", "vase",
    "animal", "vehicle", "food", "utensil"
]

clip_result = clip_classify(image_path, labels)
print("CLIP Result:", clip_result)

# ---------------- CATEGORY ----------------
category_map = {
    "giraffe": "animal", "zebra": "animal", "dog": "animal", "cat": "animal",
    "person": "person",
    "car": "vehicle", "bus": "vehicle", "train": "vehicle", "airplane": "vehicle", "bicycle": "vehicle",
    "pizza": "food", "cake": "food", "banana": "food", "apple": "food",
    "spoon": "utensil", "bowl": "utensil", "knife": "utensil", "fork": "utensil"
}

final_category = "unknown"
for obj in detected_objects:
    if obj in category_map:
        final_category = category_map[obj]
        break

if final_category == "unknown":
    final_category = clip_result

print("Detected Category:", final_category)

# ---------------- QUESTION TYPE ----------------
if "is there" in q:
    question_type = "presence"
elif "what is in" in q:
    question_type = "classification"
else:
    question_type = "unknown"

# ---------------- LOGIC ----------------
animal_list = ["giraffe", "zebra", "dog", "cat", "horse", "cow", "elephant"]
vehicle_list = ["car", "bus", "train", "airplane", "bicycle"]
food_list = ["pizza", "cake", "banana", "apple"]

if question_type == "presence":
    if "animal" in q:
        answer = "yes" if any(obj in animal_list for obj in detected_objects) else "no"
    elif "person" in q:
        answer = "yes" if "person" in detected_objects else "no"
    elif "dog" in q:
        answer = "yes" if "dog" in detected_objects else "no"
    elif "tiger" in q:
        answer = "yes" if "tiger" in detected_objects else "no"
    elif "vehicle" in q:
        answer = "yes" if any(obj in vehicle_list for obj in detected_objects) else "no"
    elif "food" in q:
        answer = "yes" if any(obj in food_list for obj in detected_objects) else "no"
    else:
        answer = "no"

elif question_type == "classification":
    answer = clip_result

else:
    img_features = cnn(image_input)
    q_tensor = encode_question(question).unsqueeze(0)
    text_features = text_encoder(q_tensor)
    text_features = text_features.mean(dim=1)
    combined = torch.cat((img_features, text_features), dim=1)
    output = classifier(combined)

    predicted_idx = torch.argmax(output, dim=1).item()
    answer = idx_to_answer[predicted_idx]

# ---------------- CONTEXT REASONING ----------------
if "what is happening" in q or "doing" in q:
    if any("person near bicycle" in r for r in relationships):
        answer = "person riding bicycle"
    elif any("person near horse" in r for r in relationships):
        answer = "person riding horse"
    elif any("food near dining table" in r for r in relationships):
        answer = "food on table"
    elif relationships:
        answer = relationships[0]
    else:
        answer = "nothing significant"

# ---------------- FINAL OUTPUT ----------------
print("\nFinal Answer:", answer)

# ---------------- GRAD-CAM ----------------
print("\n--- Grad-CAM Visualization ---")

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor):
        output = self.model(input_tensor)

        self.model.zero_grad()
        loss = output.mean()
        loss.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = torch.mean(gradients, dim=(1, 2))
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = torch.relu(cam)

        if torch.max(cam) != 0:
            cam = cam / torch.max(cam)

        return cam.detach().numpy()

def show_cam(image_path, cam):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (224, 224))

    heatmap = cv2.resize(cam, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = heatmap * 0.4 + image

    plt.imshow(cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()

try:
    print("Running Grad-CAM...")
    target_layer = list(cnn.feature_extractor.children())[-1]
    gradcam = GradCAM(cnn, target_layer)
    cam = gradcam.generate(image_input)
    show_cam(image_path, cam)

except Exception as e:
    print("Grad-CAM Error:", e)