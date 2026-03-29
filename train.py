from utils.dataset import VQADataset

# Create dataset
dataset = VQADataset(
    image_dir="data/images",
    questions_path="data/questions.json",
    annotations_path="data/annotations.json"
)

# Get one sample
img, ques, ans = dataset[0]

print("Question:", ques)
print("Answer:", ans)