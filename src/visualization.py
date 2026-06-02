import os
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageStat
from tqdm import tqdm
import logging
from src.utils import load_config
import warnings
warnings.filterwarnings("ignore")

def check_image_stats(img_path):
    try:
        if not os.path.exists(img_path):
            return {"status": "missing"}
        
        file_size = os.path.getsize(img_path)
        if file_size == 0:
            return {"status": "empty", "size": 0}

        img = cv2.imread(img_path)
        if img is None:
            return {"status": "corrupt", "size": file_size}

        h, w, c = img.shape if len(img.shape) == 3 else (*img.shape, 1)
        aspect_ratio = w / h
        is_rgb = c == 3

        # Blur (Laplacian variance)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if is_rgb else img
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Brightness
        brightness = np.mean(gray)
        
        # Contrast (RMS contrast)
        contrast = gray.std()
        
        # Noise estimation
        noise = np.std(cv2.Laplacian(gray, cv2.CV_64F))

        return {
            "status": "ok",
            "size": file_size,
            "width": w,
            "height": h,
            "channels": c,
            "aspect_ratio": aspect_ratio,
            "is_rgb": is_rgb,
            "blur_score": blur_score,
            "brightness": brightness,
            "contrast": contrast,
            "noise": noise,
            "format": img_path.split('.')[-1].lower()
        }
    except Exception as e:
        return {"status": f"broken: {str(e)}"}

def plot_class_distribution(df, save_dir):
    plt.figure(figsize=(10, 6))
    sns.countplot(y='label', data=df, order=df['label'].value_counts().index)
    plt.title("Class Distribution (Bar Chart)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "class_distribution_bar.png"))
    plt.close()

    plt.figure(figsize=(10, 10))
    df['label'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title("Class Distribution (Pie Chart)")
    plt.ylabel('')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "class_distribution_pie.png"))
    plt.close()

def plot_resolutions(stats_df, save_dir):
    plt.figure(figsize=(10, 6))
    sns.histplot(stats_df['width'] * stats_df['height'], bins=50)
    plt.title("Image Resolution Distribution (Area)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "resolution_hist.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='width', y='height', data=stats_df, alpha=0.5)
    plt.title("Image Resolution (Width vs Height)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "resolution_scatter.png"))
    plt.close()

def plot_aspect_ratios(stats_df, save_dir):
    plt.figure(figsize=(10, 6))
    sns.histplot(stats_df['aspect_ratio'], bins=50)
    plt.title("Aspect Ratio Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "aspect_ratio_hist.png"))
    plt.close()

def plot_file_sizes(stats_df, save_dir):
    plt.figure(figsize=(10, 6))
    sns.histplot(stats_df['size'] / 1024, bins=50) # KB
    plt.title("File Size Distribution (KB)")
    plt.xlabel("Size (KB)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "file_size_hist.png"))
    plt.close()

def sample_images(df, img_dir, save_dir, n_samples=5):
    classes = df['label'].unique()
    for cls in classes:
        cls_df = df[df['label'] == cls].head(n_samples)
        fig, axes = plt.subplots(1, min(n_samples, len(cls_df)), figsize=(15, 3))
        if n_samples == 1 or len(cls_df) == 1:
            axes = [axes]
        for ax, (_, row) in zip(axes, cls_df.iterrows()):
            img_path = os.path.join(img_dir, row['filename'])
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax.imshow(img)
            ax.axis('off')
        plt.suptitle(f"Samples for class: {cls}")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"sample_grid_{cls}.png"))
        plt.close()

def generate_html_report(stats_df, df, save_path):
    # Basic HTML generation
    html = f"""
    <html>
    <head><title>EDA Report</title></head>
    <body style="font-family: Arial, sans-serif; margin: 20px;">
    <h1>Exploratory Data Analysis Report</h1>
    
    <h2>Summary Statistics</h2>
    <ul>
        <li>Total Images: {len(df)}</li>
        <li>Number of Classes: {df['label'].nunique()}</li>
        <li>Missing Labels: {df['label'].isnull().sum()}</li>
        <li>Missing Images: {len(stats_df[stats_df['status'] == 'missing'])}</li>
        <li>Duplicate Images (filenames): {df['filename'].duplicated().sum()}</li>
        <li>Corrupt Images: {len(stats_df[stats_df['status'] == 'corrupt'])}</li>
        <li>Empty Files: {len(stats_df[stats_df['status'] == 'empty'])}</li>
    </ul>

    <h2>Visualizations</h2>
    <img src="figures/class_distribution_bar.png" width="600">
    <img src="figures/class_distribution_pie.png" width="600">
    <img src="figures/resolution_scatter.png" width="600">
    <img src="figures/aspect_ratio_hist.png" width="600">
    <img src="figures/file_size_hist.png" width="600">
    
    <h2>Outliers</h2>
    """
    
    # Add outlier info
    if 'width' in stats_df.columns:
        areas = stats_df['width'] * stats_df['height']
        q1 = areas.quantile(0.05)
        q99 = areas.quantile(0.95)
        html += f"<p>Extremely Small Images (< 5th percentile): {len(areas[areas < q1])}</p>"
        html += f"<p>Extremely Large Images (> 95th percentile): {len(areas[areas > q99])}</p>"
    
    html += "</body></html>"
    with open(save_path, 'w') as f:
        f.write(html)

def analyze_dataset(config):
    images_dir = config['data']['images_dir']
    labels_file = config['data']['labels_file']
    reports_dir = "reports"
    figures_dir = os.path.join(reports_dir, "figures")
    
    os.makedirs(figures_dir, exist_ok=True)
    
    logging.info(f"Reading labels from {labels_file}")
    df = pd.read_csv(labels_file)
    
    # Analyze images
    stats = []
    logging.info("Analyzing images (quality, resolution, sizes)...")
    for filename in tqdm(df['filename']):
        img_path = os.path.join(images_dir, filename)
        img_stats = check_image_stats(img_path)
        img_stats['filename'] = filename
        stats.append(img_stats)
        
    stats_df = pd.DataFrame(stats)
    
    # Merge
    merged_df = pd.merge(df, stats_df, on='filename')
    
    # Plotting
    logging.info("Generating visualizations...")
    plot_class_distribution(merged_df, figures_dir)
    
    ok_stats = merged_df[merged_df['status'] == 'ok']
    if not ok_stats.empty:
        plot_resolutions(ok_stats, figures_dir)
        plot_aspect_ratios(ok_stats, figures_dir)
        plot_file_sizes(ok_stats, figures_dir)
    
    logging.info("Generating sample grids...")
    sample_images(df, images_dir, figures_dir)
    
    logging.info("Generating HTML report...")
    generate_html_report(stats_df, df, os.path.join(reports_dir, "eda_report.html"))
    logging.info(f"EDA Report saved to {os.path.join(reports_dir, 'eda_report.html')}")
