import os
import cv2
import torch
import numpy as np
import joblib
import matplotlib.pyplot as plt
from src.utils import get_device
from src.train import get_model
from src.preprocessing import get_val_transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import logging

class InferencePipeline:
    def __init__(self, config):
        self.device = get_device()
        self.config = config
        self.img_size = config['training']['image_size']
        self.tfms = get_val_transforms(self.img_size)
        
        self.le = joblib.load("models/label_encoder.pkl")
        self.classes = self.le.classes_
        num_classes = len(self.classes)
        
        model_name = config['model']['name']
        self.model = get_model(model_name, num_classes, pretrained=False)
        
        best_model_path = os.path.join(config['logging']['checkpoint_dir'], "best_model.pt")
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()

    def predict_image(self, image_path, save_cam=True):
        if not os.path.exists(image_path):
            return {"error": f"Image {image_path} not found"}

        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        tensor_img = self.tfms(image=img_rgb)['image'].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor_img)
            probs = torch.softmax(outputs, dim=1).squeeze().cpu().numpy()
            
        top_indices = np.argsort(probs)[::-1]
        
        result = {
            "predicted_class": self.classes[top_indices[0]],
            "confidence": float(probs[top_indices[0]]),
            "top_5_predictions": [
                {"class": self.classes[idx], "confidence": float(probs[idx])} 
                for idx in top_indices[:5]
            ]
        }
        
        if save_cam:
            self.generate_gradcam(tensor_img, img_rgb, top_indices[0], image_path)
            
        return result

    def generate_gradcam(self, tensor_img, img_rgb, target_category, image_path):
        target_layers = []
        if hasattr(self.model, 'layer4'): # ResNet
            target_layers = [self.model.layer4[-1]]
        elif hasattr(self.model, 'features'): # EfficientNet
            target_layers = [self.model.features[-1]]
            
        if not target_layers:
            logging.warning("GradCAM not supported for this model architecture yet.")
            return
            
        cam = GradCAM(model=self.model, target_layers=target_layers)
        targets = [ClassifierOutputTarget(target_category)]
        
        grayscale_cam = cam(input_tensor=tensor_img, targets=targets)[0, :]
        
        img_normalized = cv2.resize(img_rgb, (self.img_size, self.img_size)) / 255.0
        cam_image = show_cam_on_image(img_normalized, grayscale_cam, use_rgb=True)
        
        os.makedirs("reports/figures", exist_ok=True)
        base_name = os.path.basename(image_path)
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(img_normalized)
        plt.title("Original")
        plt.axis('off')
        plt.subplot(1, 2, 2)
        plt.imshow(cam_image)
        plt.title(f"GradCAM ({self.classes[target_category]})")
        plt.axis('off')
        
        save_path = f"reports/figures/gradcam_{base_name}"
        plt.savefig(save_path)
        plt.close()
        logging.info(f"Saved GradCAM visualization to {save_path}")

    def predict_batch(self, image_paths):
        results = []
        for path in image_paths:
            res = self.predict_image(path, save_cam=False)
            results.append({path: res})
        return results

def run_inference(config, image_path):
    pipeline = InferencePipeline(config)
    result = pipeline.predict_image(image_path, save_cam=True)
    import json
    print(json.dumps(result, indent=2))
