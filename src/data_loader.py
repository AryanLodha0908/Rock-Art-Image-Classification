import os
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import logging

class ImageDataset(Dataset):
    def __init__(self, df, img_dir, transforms=None):
        self.df = df
        self.img_dir = img_dir
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])
        
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            # Fallback to zeros if image is corrupt to avoid breaking training loop
            logging.warning(f"Failed to load image: {img_path}. Returning zero tensor.")
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transforms:
            augmented = self.transforms(image=img)
            img = augmented['image']

        label = row['label_encoded']
        return img, torch.tensor(label, dtype=torch.long)

def split_and_prepare_data(config):
    """Splits dataset and saves CSVs, encodes labels."""
    labels_file = config['data']['labels_file']
    images_dir = config['data']['images_dir']
    
    train_pct = config['data']['train_split']
    val_pct = config['data']['val_split']
    test_pct = config['data']['test_split']
    
    df = pd.read_csv(labels_file)
    
    # Filter out missing images
    valid_images = []
    for f in df['filename']:
        if os.path.exists(os.path.join(images_dir, f)):
            valid_images.append(True)
        else:
            valid_images.append(False)
    df = df[valid_images].reset_index(drop=True)
    
    logging.info(f"Total valid images found: {len(df)}")
    
    # Label encoding
    le = LabelEncoder()
    df['label_encoded'] = le.fit_transform(df['label'])
    
    # Save label encoder
    os.makedirs("models", exist_ok=True)
    joblib.dump(le, "models/label_encoder.pkl")
    
    # Split
    # Stratify requires at least 2 samples per class, filter rare classes if necessary or disable stratify
    try:
        train_df, temp_df = train_test_split(df, test_size=(val_pct + test_pct), stratify=df['label_encoded'], random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=(test_pct / (val_pct + test_pct)), stratify=temp_df['label_encoded'], random_state=42)
    except ValueError as e:
        logging.warning(f"Stratified split failed: {e}. Falling back to random split.")
        train_df, temp_df = train_test_split(df, test_size=(val_pct + test_pct), random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=(test_pct / (val_pct + test_pct)), random_state=42)

    # Save splits
    train_df.to_csv("data/train_split.csv", index=False)
    val_df.to_csv("data/val_split.csv", index=False)
    test_df.to_csv("data/test_split.csv", index=False)
    
    logging.info(f"Splits saved: Train({len(train_df)}), Val({len(val_df)}), Test({len(test_df)})")
    
    return train_df, val_df, test_df, le

def get_dataloaders(config, train_transforms=None, val_transforms=None):
    if not os.path.exists("data/train_split.csv"):
        logging.info("Splits not found. Creating splits...")
        train_df, val_df, test_df, le = split_and_prepare_data(config)
    else:
        train_df = pd.read_csv("data/train_split.csv")
        val_df = pd.read_csv("data/val_split.csv")
        test_df = pd.read_csv("data/test_split.csv")
        le = joblib.load("models/label_encoder.pkl")
        
    img_dir = config['data']['images_dir']
    batch_size = config['training']['batch_size']
    num_workers = config['training'].get('num_workers', 4)

    train_dataset = ImageDataset(train_df, img_dir, transforms=train_transforms)
    val_dataset = ImageDataset(val_df, img_dir, transforms=val_transforms)
    test_dataset = ImageDataset(test_df, img_dir, transforms=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, len(le.classes_)
