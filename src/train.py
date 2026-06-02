import os
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torchvision import models
from torch.utils.tensorboard import SummaryWriter
import wandb
from tqdm import tqdm
from src.data_loader import get_dataloaders
from src.preprocessing import get_train_transforms, get_val_transforms
from src.utils import get_device
import joblib

def get_model(model_name, num_classes, pretrained=True):
    if model_name.startswith("resnet"):
        model = getattr(models, model_name)(pretrained=pretrained)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name.startswith("efficientnet"):
        model = getattr(models, model_name)(pretrained=pretrained)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name.startswith("convnext"):
        model = getattr(models, model_name)(pretrained=pretrained)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
    elif model_name.startswith("vit"):
        model = getattr(models, model_name)(pretrained=pretrained)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Model {model_name} not supported.")
    return model

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                logging.info(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            logging.info(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...')
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_loss

def train_model(config):
    device = get_device()
    logging.info(f"Using device: {device}")
    
    # Setup WandB
    use_wandb = config['logging'].get('use_wandb', False)
    if use_wandb:
        wandb.init(project=config['logging']['wandb_project'], config=config)
    
    # Tensorboard
    tb_writer = SummaryWriter(log_dir=config['logging']['tensorboard_dir'])
    
    img_size = config['training']['image_size']
    train_tfms = get_train_transforms(img_size)
    val_tfms = get_val_transforms(img_size)
    
    train_loader, val_loader, _, num_classes = get_dataloaders(config, train_tfms, val_tfms)
    
    model_name = config['model']['name']
    model = get_model(model_name, num_classes, config['model']['pretrained'])
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    if config['training']['optimizer'].lower() == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=float(config['training']['weight_decay']))
    else:
        optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
        
    # Learning Rate Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    epochs = config['training']['epochs']
    patience = config['training']['patience']
    mixed_precision = config['training'].get('mixed_precision', True)
    
    scaler = GradScaler(enabled=mixed_precision)
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    
    os.makedirs(config['logging']['checkpoint_dir'], exist_ok=True)
    best_model_path = os.path.join(config['logging']['checkpoint_dir'], "best_model.pt")
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            with autocast(enabled=mixed_precision):
                outputs = model(images)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            loop.set_postfix(loss=loss.item())
            
        epoch_train_loss = train_loss / total
        epoch_train_acc = train_correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                with autocast(enabled=mixed_precision):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        scheduler.step(epoch_val_loss)
        
        logging.info(f"Epoch {epoch+1}: Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f}, Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")
        
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)
        
        tb_writer.add_scalar('Loss/train', epoch_train_loss, epoch)
        tb_writer.add_scalar('Loss/val', epoch_val_loss, epoch)
        tb_writer.add_scalar('Accuracy/train', epoch_train_acc, epoch)
        tb_writer.add_scalar('Accuracy/val', epoch_val_acc, epoch)
        
        if use_wandb:
            wandb.log({
                "epoch": epoch+1,
                "train_loss": epoch_train_loss,
                "val_loss": epoch_val_loss,
                "train_acc": epoch_train_acc,
                "val_acc": epoch_val_acc,
                "lr": optimizer.param_groups[0]['lr']
            })
            
        early_stopping(epoch_val_loss, model, best_model_path)
        if early_stopping.early_stop:
            logging.info("Early stopping triggered")
            break
            
    tb_writer.close()
    if use_wandb:
        wandb.finish()
        
    joblib.dump(history, os.path.join(config['logging']['checkpoint_dir'], "training_history.pkl"))
    logging.info("Training completed. Model and history saved.")
