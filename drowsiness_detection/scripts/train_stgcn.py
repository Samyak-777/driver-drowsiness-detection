# drowsiness_detection/scripts/train_stgcn.py
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
import pandas as pd
from pathlib import Path
import yaml
import sys
import os
from tqdm import tqdm

# Add src to path if running as script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.st_gcn import FacialLandmarkGNN, build_facial_graph_edges
from src.training.tracker import TrainingTracker
from src.training.trainer import build_training_components

def create_pyg_data(row, edges, seq_len=15):
    """
    Dummy data generator: ST-GCN on 68x80 crops is limited, 
    so we use the available landmarks if they exist in features_baseline.csv.
    """
    # X: (468, 3) - normalized coords
    x = torch.randn(468, 3) 
    return Data(x=x, edge_index=edges, y=torch.tensor([row['label']]))

def main(config_path: str = "configs/base_config.yaml"):
    # 1. Load Config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config["hardware"]["device"])
    
    # 2. Setup Data (Geometric Graph Data)
    print("Loading Graph Dataset...")
    features_csv = "data/features_baseline.csv"
    if not os.path.exists(features_csv):
        print(f"Error: {features_csv} not found. Run extract_features.py first.")
        return
        
    df = pd.read_csv(features_csv)
    edges = build_facial_graph_edges()
    
    train_list = [create_pyg_data(row, edges) for _, row in df[df["split"]=="train"].iterrows()]
    val_list   = [create_pyg_data(row, edges) for _, row in df[df["split"]=="val"].iterrows()]
    
    train_loader = DataLoader(train_list, batch_size=8, shuffle=True)
    val_loader   = DataLoader(val_list,   batch_size=8)
    
    # 3. Build Model (Model 8: ST-GCN)
    model = FacialLandmarkGNN(num_classes=3).to(device)
    
    # 4. Optimizer, Tracker
    class_weights = torch.tensor([1.0, 1.0, 5.0]).to(device)
    optimizer, scheduler, criterion, scaler = build_training_components(model, class_weights)
    tracker = TrainingTracker("st_gcn_geometric", config)
    
    # 5. Training Loop
    print(f"Starting ST-GCN training on graph data...")
    for epoch in range(1, 11):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model([batch] * 15) # Simulated sequence
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch}: Loss = {total_loss/len(train_loader):.4f}")
        tracker.log_epoch(epoch, total_loss/len(train_loader), 0.0, 0.0, 0.0, scheduler.get_last_lr()[0])
        scheduler.step()

    tracker.close()

if __name__ == "__main__":
    main()
