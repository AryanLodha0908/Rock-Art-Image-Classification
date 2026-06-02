import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import os
import matplotlib.pyplot as plt
import logging

def get_train_transforms(image_size=224):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=(-15, 15), p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.CoarseDropout(max_holes=8, max_height=int(image_size*0.1), max_width=int(image_size*0.1), min_holes=1, min_height=1, min_width=1, p=0.5), # Random Erasing
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # ImageNet
        ToTensorV2()
    ])

def get_val_transforms(image_size=224):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def generate_preview_images(image_path, save_dir, image_size=224, num_previews=5):
    """Generates preview images of augmentations."""
    os.makedirs(save_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        logging.warning(f"Could not read {image_path} for preview generation.")
        return
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Use transform without normalization/tensor for visualization
    vis_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=(-15, 15), p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.CoarseDropout(max_holes=8, max_height=int(image_size*0.1), max_width=int(image_size*0.1), min_holes=1, min_height=1, min_width=1, p=0.5)
    ])

    fig, axes = plt.subplots(1, num_previews + 1, figsize=(15, 3))
    axes[0].imshow(cv2.resize(img, (image_size, image_size)))
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    for i in range(1, num_previews + 1):
        augmented = vis_transform(image=img)['image']
        axes[i].imshow(augmented)
        axes[i].set_title(f"Aug {i}")
        axes[i].axis('off')
        
    plt.tight_layout()
    base_name = os.path.basename(image_path)
    save_path = os.path.join(save_dir, f"preview_{base_name}")
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Saved augmentation preview to {save_path}")
