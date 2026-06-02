import argparse
import logging
from src.utils import load_config, setup_logging, set_seed

def main():
    parser = argparse.ArgumentParser(description="Image Classification Pipeline CLI")
    parser.add_argument("command", choices=["analyze", "preprocess", "train", "evaluate", "infer"], help="Command to run")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--image", default=None, help="Path to image for inference")
    
    args = parser.parse_args()
    
    # Initialize basic setup
    setup_logging()
    set_seed()
    
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        logging.error(e)
        return

    logging.info(f"Starting pipeline with command: {args.command}")

    if args.command == "analyze":
        logging.info("Running Phase 1: Dataset Analysis...")
        from src.visualization import analyze_dataset
        analyze_dataset(config)
        
    elif args.command == "preprocess":
        logging.info("Running Phase 2 & 3: Data Preprocessing and Splitting...")
        from src.data_loader import split_and_prepare_data
        from src.preprocessing import generate_preview_images
        import pandas as pd
        import os
        
        # Split data
        train_df, _, _, _ = split_and_prepare_data(config)
        
        # Generate some previews
        logging.info("Generating augmentation previews...")
        sample_img = train_df.iloc[0]['filename']
        sample_path = os.path.join(config['data']['images_dir'], sample_img)
        generate_preview_images(sample_path, "reports/figures/", image_size=config['training']['image_size'])
        logging.info("Preprocessing complete.")

    elif args.command == "train":
        logging.info("Running Phase 4: Model Training...")
        from src.train import train_model
        train_model(config)

    elif args.command == "evaluate":
        logging.info("Running Phase 5: Model Evaluation...")
        from src.evaluate import evaluate_model
        evaluate_model(config)

    elif args.command == "infer":
        if not args.image:
            logging.error("Please provide an image path using --image for inference.")
            return
        logging.info(f"Running Phase 7 & 8: Inference and Explainability on {args.image}...")
        from src.inference import run_inference
        run_inference(config, args.image)

if __name__ == "__main__":
    main()
