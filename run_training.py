import logging
from src.data_preprocessing import load_uci_sms_dataset, merge_datasets
from src.model_training import train_all_models
import pandas as pd
import os

logging.basicConfig(level=logging.INFO)

def main():
    config_path = "config.yaml"
    uci_path = "data/raw/SMSSpamCollection"
    
    if not os.path.exists(uci_path):
        print(f"Error: {uci_path} not found. Please run setup_toy_data.py first.")
        return

    print("Loading dataset...")
    uci_df = load_uci_sms_dataset(uci_path)
    
    # Using empty df for enron as we don't have it
    enron_df = pd.DataFrame(columns=["label", "text"])
    
    df = merge_datasets(uci_df, enron_df)
    
    print("Starting training (this may take a minute)...")
    trained_models, results_df = train_all_models(df, config_path)
    
    print("\nTraining Results:")
    print(results_df)
    print("\nBest model saved to models/best_model.pkl")

if __name__ == "__main__":
    main()
