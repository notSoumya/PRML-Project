import os
import requests
import json

# load questions
with open("data/questions.json") as f:
    questions_data = json.load(f)

questions = questions_data["questions"]

# get unique image ids (first 100)
image_ids = list(set(q["image_id"] for q in questions))[:100]

# create images folder
import os
import requests

# create folder
import os
import requests

os.makedirs("data/images", exist_ok=True)

print("Downloading images...")

for i in range(1, 101):
    img_id_str = str(i).zfill(12)
    url = f"http://images.cocodataset.org/train2014/COCO_train2014_{img_id_str}.jpg"
    save_path = f"data/images/COCO_train2014_{img_id_str}.jpg"

    try:
        response = requests.get(url, timeout=10)

        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print(f"Downloaded {img_id_str}")
        else:
            print(f"Skipped {img_id_str} (Not Found)")

    except Exception as e:
        print(f"Failed {img_id_str}")