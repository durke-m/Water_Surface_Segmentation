import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm # This creates beautiful progress bars in the terminal
import os

# Import your custom files
from dataset import WaterDataset, get_transforms
from model import UNet

# --- HYPERPARAMETERS ---
LEARNING_RATE = 1e-4
BATCH_SIZE = 8       # Colab GPUs can usually handle 8 or 16 for 256x256 images
NUM_EPOCHS = 10      # We will start small just to test the baseline
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Define folder paths
TRAIN_IMG_DIR = "data/train/images"
TRAIN_MASK_DIR = "data/train/masks"

def train_fn(loader, model, optimizer, loss_fn):
    """
    This function handles exactly one epoch of training.
    """
    loop = tqdm(loader, desc="Training")
    
    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(DEVICE)
        targets = targets.float().to(DEVICE)

        # Forward pass
        predictions = model(data)
        loss = loss_fn(predictions, targets)

        # Backward pass (update weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update the progress bar with the current loss
        loop.set_postfix(loss=loss.item())

def main():
    print(f"Starting training on {DEVICE}...")

    # 1. Initialize Model, Loss, and Optimizer
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    
    # BCEWithLogitsLoss is the gold standard for binary segmentation (water vs. land)
    loss_fn = nn.BCEWithLogitsLoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 2. Setup Data Pipeline
    train_dataset = WaterDataset(
        image_dir=TRAIN_IMG_DIR,
        mask_dir=TRAIN_MASK_DIR,
        transform=get_transforms(),
        is_train=True # Triggers your 4x rotation magic!
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True, # Shuffle the deck every epoch
        num_workers=2,
        pin_memory=True # Speeds up data transfer to the GPU
    )

    # 3. The Epoch Loop
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]")
        
        train_fn(train_loader, model, optimizer, loss_fn)
        
        # Save the model weights after every epoch
        os.makedirs("saved_models", exist_ok=True)
        torch.save(model.state_dict(), f"saved_models/unet_baseline_epoch_{epoch+1}.pth")

    print("\nTraining complete! Baseline model saved.")

if __name__ == "__main__":
    main()