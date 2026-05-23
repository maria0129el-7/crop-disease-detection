import os
import random
import shutil

# Source folders from PlantVillage dataset
healthy_source = r"C:\Users\hp\Downloads\archive (4)\PlantVillage\Potato___healthy"
early_blight_source = r"C:\Users\hp\Downloads\archive (4)\PlantVillage\Potato___Early_blight"
late_blight_source = r"C:\Users\hp\Downloads\archive (4)\PlantVillage\Potato___Late_blight"

# Destination folders
train_healthy = "data/train/healthy"
val_healthy = "data/val/healthy"

train_diseased = "data/train/diseased"
val_diseased = "data/val/diseased"

# Create destination folders if they don't exist
os.makedirs(train_healthy, exist_ok=True)
os.makedirs(val_healthy, exist_ok=True)
os.makedirs(train_diseased, exist_ok=True)
os.makedirs(val_diseased, exist_ok=True)

# Function to split dataset
def split_images(source_folder, train_folder, val_folder, split_ratio=0.8):

    # Get all image names
    images = os.listdir(source_folder)

    # Shuffle images randomly
    random.shuffle(images)

    # Calculate split index
    split_index = int(len(images) * split_ratio)

    # Split into train and validation
    train_images = images[:split_index]
    val_images = images[split_index:]

    # Copy training images
    for image in train_images:

        src_path = os.path.join(source_folder, image)
        dst_path = os.path.join(train_folder, image)

        shutil.copy(src_path, dst_path)

    # Copy validation images
    for image in val_images:

        src_path = os.path.join(source_folder, image)
        dst_path = os.path.join(val_folder, image)

        shutil.copy(src_path, dst_path)

# Split healthy potato images
split_images(
    healthy_source,
    train_healthy,
    val_healthy
)

# Split early blight images
split_images(
    early_blight_source,
    train_diseased,
    val_diseased
)

# Split late blight images
split_images(
    late_blight_source,
    train_diseased,
    val_diseased
)

print("Dataset split completed successfully!")