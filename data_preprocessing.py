import os
import shutil
import random
from tqdm import tqdm

RAW_DIR = "raw_data/Garbage classification/Garbage classification"
PROCESSED_DIR = "processed_data"
SPLIT_RATIOS = (0.7, 0.2, 0.1)  # train, val, test

def create_dirs():
    for split in ["train", "val", "test"]:
        for category in os.listdir(RAW_DIR):
            os.makedirs(os.path.join(PROCESSED_DIR, split, category), exist_ok=True)

def split_and_copy():
    for category in os.listdir(RAW_DIR):
        src_folder = os.path.join(RAW_DIR, category)

        # only proceed if it's a folder (category dir)
        if not os.path.isdir(src_folder):
            continue

        # filter only image files
        images = [f for f in os.listdir(src_folder)
                  if os.path.isfile(os.path.join(src_folder, f))
                  and f.lower().endswith((".jpg", ".jpeg", ".png"))]

        if len(images) == 0:
            print(f"⚠ No images found in {src_folder}, skipping...")
            continue

        random.shuffle(images)
        train_split = int(SPLIT_RATIOS[0] * len(images))
        val_split = int(SPLIT_RATIOS[1] * len(images))

        for i, img in enumerate(tqdm(images, desc=f"Processing {category}")):
            if i < train_split:
                dst = os.path.join(PROCESSED_DIR, "train", category, img)
            elif i < train_split + val_split:
                dst = os.path.join(PROCESSED_DIR, "val", category, img)
            else:
                dst = os.path.join(PROCESSED_DIR, "test", category, img)

            shutil.copy(os.path.join(src_folder, img), dst)

if __name__ == "__main__":
    print(">>\nProcessing images and splitting dataset...\n")
    if os.path.exists(PROCESSED_DIR):
        shutil.rmtree(PROCESSED_DIR)
    create_dirs()
    split_and_copy()
    print("\n✅ Image preprocessing complete. Dataset ready in 'processed_data'")
