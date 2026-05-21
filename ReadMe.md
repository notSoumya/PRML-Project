#  Visual Question Answering (VQA) – Image + Language Reasoning

##  Overview

This project is a simple but fairly complete attempt at building a **Visual Question Answering system** — basically, you give it an image and ask a question, and it tries to answer based on what it “sees”.

Instead of relying on just one model, the pipeline combines multiple components:

* a CNN for visual features
* object detection to understand what's inside the image
* text encoding for the question
* CLIP for image-text alignment
* and a small rule-based layer to make the final decision

The idea was to keep things **modular and interpretable**, rather than a black-box model.

---

##  What it does

* Detects objects in the image (like person, car, dog, etc.)
* Understands the question in basic natural language
* Uses CLIP to relate the image and question
* Applies simple reasoning depending on the question type
* Shows a Grad-CAM heatmap to explain *where the model is looking*

---

##  Requirements

Install the main dependencies:

```bash
pip install torch torchvision matplotlib numpy pillow opencv-python
```

---

##  Project Structure

```
VQA_Project/
│
├── data/
│   ├── images/              # input images (COCO format)
│   └── custom_data.json     # dataset (image, question, answer)
│
├── models/
│   ├── cnn_encoder.py
│   ├── text_encoder.py
│   ├── vqa_model.py
│
├── utils/
│   ├── preprocessing.py
│   ├── gradcam.py     # Grad-CAM
│   └── object_detector.py
|   └── scene_reasoning.py
|   └── clip_model.py
|
|
│
├── train.py
├── config.py
└── README.md
```

---

##  How to Run

1. Go to the project folder:

```bash
cd VQA_Project
```

2. Run the main script:

```bash
python train.py
```

3. When prompted, enter:

* image filename (must be inside `data/images/`)
* your question

Example:

```
Image: 000000123456.jpg  
Question: What is the person holding?
```

---

## 📂 Dataset

* Based on COCO-style images
* Stored in:

```
data/custom_data.json
```

Example entry:

```json
{
  "image": "000000123456.jpg",
  "question": "What is on the table?",
  "answer": "book"
}
```

---

## Output

For each query, you’ll see:

* detected objects
* CLIP-based prediction
* final answer
* Grad-CAM visualization

---