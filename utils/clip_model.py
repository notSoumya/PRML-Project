import torch
import clip
from PIL import Image

# ---------------- DEVICE ----------------
device = "cpu"  # change to "cuda" if GPU available

# ---------------- LOAD MODEL ----------------
model, preprocess = clip.load("ViT-B/32", device=device)

# ---------------- MAIN FUNCTION ----------------
def clip_classify(image_path, labels):
    """
    Input:
        image_path -> path to image
        labels -> list of possible text labels

    Output:
        best matching label
    """

    # Load and preprocess image
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    # Convert labels to CLIP text format
    text = clip.tokenize(labels).to(device)

    # Run model
    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text)

        # Compute similarity
        similarity = (image_features @ text_features.T).softmax(dim=-1)

    # Get best label
    best_index = similarity.argmax().item()

    return labels[best_index]