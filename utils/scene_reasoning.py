import numpy as np

def get_relationships(objects):

    relationships = []

    for i in range(len(objects)):
        for j in range(i+1, len(objects)):

            obj1 = objects[i]
            obj2 = objects[j]

            name1 = obj1["name"]
            name2 = obj2["name"]

            box1 = obj1["box"]
            box2 = obj2["box"]

            # centers
            x1 = (box1[0] + box1[2]) / 2
            y1 = (box1[1] + box1[3]) / 2

            x2 = (box2[0] + box2[2]) / 2
            y2 = (box2[1] + box2[3]) / 2

            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)

            if dist < 150:
                relationships.append(f"{name1} near {name2}")

            if y1 < y2:
                relationships.append(f"{name1} above {name2}")
            else:
                relationships.append(f"{name1} below {name2}")

    return list(set(relationships))