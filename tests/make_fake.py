"""Write a tiny made-up dataset shaped like DENTEX, to test the pipeline without real data."""
import json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

def make(root, n=24, seed=0):
    rng = random.Random(seed)
    for folder, third in (("quadrant_enumeration", False), ("quadrant-enumeration-disease", True)):
        d = Path(root) / folder
        (d / "xrays").mkdir(parents=True, exist_ok=True)
        cats = lambda names: [{"id": i, "name": x} for i, x in enumerate(names)]
        data = {"images": [], "annotations": [], "categories_1": cats("1234"), "categories_2": cats("12345678")}
        if third:
            data["categories_3"] = cats(["Impacted", "Caries", "Periapical Lesion", "Deep Caries"])
        k = 0
        for i in range(n):
            noise = np.random.default_rng(seed + i + 100 * third).integers(0, 90, (20, 40), dtype=np.uint8)
            img = Image.fromarray(noise).resize((640, 320))
            draw = ImageDraw.Draw(img)
            data["images"].append({"id": i, "file_name": f"{folder[-3:]}_{i}.png", "width": 640, "height": 320})
            for _ in range(rng.randint(2, 5)):
                c = rng.randrange(4)
                x, y = rng.randint(10, 560), rng.randint(10, 230)
                draw.rectangle([x, y, x + 60, y + 70], fill=130 + 40 * c)
                ann = {"id": k, "image_id": i, "bbox": [x, y, 60, 70], "category_id_1": c,
                       "category_id_2": rng.randrange(8)}
                if third:
                    ann["category_id_3"] = c
                data["annotations"].append(ann)
                k += 1
            img.save(d / "xrays" / data["images"][-1]["file_name"])
        (d / f"train_{folder}.json").write_text(json.dumps(data))

if __name__ == "__main__":
    make(sys.argv[1])
