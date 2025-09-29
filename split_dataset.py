import os
import shutil
import random

source_dir = 'dataset'
target_dir = 'dataset_split'
split_ratio = 0.8  # 80% train, 20% test

for category in ['closed_eye', 'open_eye']:
    path = os.path.join(source_dir, category)
    images = os.listdir(path)
    random.shuffle(images)
    
    split_point = int(len(images) * split_ratio)
    train_images = images[:split_point]
    test_images = images[split_point:]

    for mode in ['train', 'test']:
        dest_dir = os.path.join(target_dir, mode, category)
        os.makedirs(dest_dir, exist_ok=True)

    for img in train_images:
        shutil.copy(os.path.join(path, img), os.path.join(target_dir, 'train', category, img))
    for img in test_images:
        shutil.copy(os.path.join(path, img), os.path.join(target_dir, 'test', category, img))

print("Dataset split into train/test folders successfully!")
