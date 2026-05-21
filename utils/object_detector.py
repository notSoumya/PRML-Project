import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from PIL import Image

device = "cpu"

model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.to(device)
model.eval()

COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"
]

def detect_objects_with_boxes(image_path, threshold=0.6):
    image = Image.open(image_path).convert("RGB")
    img_tensor = F.to_tensor(image).to(device)

    with torch.no_grad():
        prediction = model([img_tensor])[0]

    objects = []

    for box, label, score in zip(
        prediction["boxes"], prediction["labels"], prediction["scores"]
    ):
        if score >= threshold:

            label_idx = int(label.item())

            if label_idx >= len(COCO_CLASSES):
                obj_name = "unknown"
            else:
                obj_name = COCO_CLASSES[label_idx]

            objects.append({
                "name": obj_name,
                "box": box.cpu().numpy()
            })

    return objects