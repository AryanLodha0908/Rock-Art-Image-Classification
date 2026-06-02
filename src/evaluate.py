import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
from src.data_loader import get_dataloaders
from src.preprocessing import get_val_transforms
from src.train import get_model
from src.utils import get_device
import joblib
import logging

def plot_training_history(history_path, save_dir):
    if not os.path.exists(history_path):
        logging.warning("Training history not found for plotting.")
        return
        
    history = joblib.load(history_path)
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'], label='Val Acc')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_history.png"))
    plt.close()

def plot_confusion_matrix(cm, classes, save_dir):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"))
    plt.close()

def plot_roc_curve(y_true, y_probs, num_classes, classes, save_dir):
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        # Convert true labels to binary for the current class
        y_true_bin = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true_bin, y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{classes[i]} (AUC = {roc_auc:.2f})')
        
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "roc_curve.png"))
    plt.close()

def evaluate_model(config):
    device = get_device()
    img_size = config['training']['image_size']
    val_tfms = get_val_transforms(img_size)
    
    # We only need test_loader for evaluation
    _, _, test_loader, num_classes = get_dataloaders(config, None, val_tfms)
    
    model_name = config['model']['name']
    model = get_model(model_name, num_classes, pretrained=False)
    
    best_model_path = os.path.join(config['logging']['checkpoint_dir'], "best_model.pt")
    if not os.path.exists(best_model_path):
        logging.error(f"Model checkpoint not found at {best_model_path}")
        return
        
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    le = joblib.load("models/label_encoder.pkl")
    classes = le.classes_
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    logging.info("Evaluating on test set...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Classification Report
    report = classification_report(all_labels, all_preds, target_names=classes)
    logging.info("\n" + report)
    with open("reports/classification_report.txt", "w") as f:
        f.write(report)
        
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    os.makedirs("reports/figures", exist_ok=True)
    plot_confusion_matrix(cm, classes, "reports/figures")
    
    # ROC Curves
    plot_roc_curve(all_labels, all_probs, num_classes, classes, "reports/figures")
    
    # Plot Training History
    history_path = os.path.join(config['logging']['checkpoint_dir'], "training_history.pkl")
    plot_training_history(history_path, "reports/figures")
    
    # Error Analysis
    test_df = pd.read_csv("data/test_split.csv")
    test_df['predicted_idx'] = all_preds
    test_df['predicted_label'] = le.inverse_transform(all_preds)
    test_df['confidence'] = np.max(all_probs, axis=1)
    
    wrong_preds = test_df[test_df['label_encoded'] != test_df['predicted_idx']]
    most_confident_wrong = wrong_preds.sort_values(by='confidence', ascending=False).head(10)
    least_confident = test_df.sort_values(by='confidence', ascending=True).head(10)
    
    most_confident_wrong.to_csv("reports/most_confident_wrong.csv", index=False)
    least_confident.to_csv("reports/least_confident_predictions.csv", index=False)
    
    # Generate HTML Report
    html_content = f"""
    <html>
    <head><title>Model Performance Report</title></head>
    <body style="font-family: Arial, sans-serif; margin: 20px;">
    <h1>Model Performance Report</h1>
    
    <h2>Classification Report</h2>
    <pre>{report}</pre>
    
    <h2>Visualizations</h2>
    <div style="display: flex; flex-wrap: wrap; gap: 20px;">
        <div>
            <h3>Confusion Matrix</h3>
            <img src="figures/confusion_matrix.png" width="500">
        </div>
        <div>
            <h3>ROC Curve</h3>
            <img src="figures/roc_curve.png" width="500">
        </div>
        <div>
            <h3>Training History</h3>
            <img src="figures/training_history.png" width="800">
        </div>
    </div>
    
    <h2>Error Analysis (Most Confident Wrong)</h2>
    <p>See reports/most_confident_wrong.csv for details.</p>
    </body>
    </html>
    """
    
    with open("reports/model_report.html", "w") as f:
        f.write(html_content)
        
    logging.info("Evaluation complete. Artifacts and model_report.html saved in reports directory.")
