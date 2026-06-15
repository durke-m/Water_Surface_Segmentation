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
VAL_IMG_DIR = "data/val/images"
VAL_MASK_DIR = "data/val/masks"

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
    print(f"Starting pipeline on {DEVICE}...")

    # --- NEW: Google Drive Path and Resume Switch ---
    # Change this path if you want to save it inside a specific Drive folder
    SAVE_DIR = "/content/drive/MyDrive/IS_Project_Models" 
    LOAD_MODEL = False # Change to True if Colab crashes and you need to resume
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    LATEST_CHECKPOINT = os.path.join(SAVE_DIR, "unet_baseline_latest.pth")
    BEST_CHECKPOINT = os.path.join(SAVE_DIR, "unet_baseline_best.pth")
    # ------------------------------------------------

    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- NEW: Load the saved weights if resuming ---
    if LOAD_MODEL and os.path.exists(LATEST_CHECKPOINT):
        print("=> Loading saved checkpoint...")
        # We use map_location=DEVICE to ensure it loads correctly whether on CPU or GPU
        model.load_state_dict(torch.load(LATEST_CHECKPOINT, map_location=DEVICE))
        print("=> Checkpoint loaded successfully! Resuming training.")
    # -----------------------------------------------

    # Training Data
    train_dataset = WaterDataset(image_dir=TRAIN_IMG_DIR, mask_dir=TRAIN_MASK_DIR, transform=get_transforms(), is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    # Validation Data 
    val_dataset = WaterDataset(image_dir=VAL_IMG_DIR, mask_dir=VAL_MASK_DIR, transform=get_transforms(), is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    best_dice = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch [{epoch+1}/{NUM_EPOCHS}] ---")
        
        train_loss = train_fn(train_loader, model, optimizer, loss_fn)
        val_loss, val_dice = check_validation(val_loader, model, loss_fn)
        
        # --- UPDATED: Save to Google Drive ---
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), BEST_CHECKPOINT)
            print(f"=> Saved new BEST model checkpoint to Drive with Dice: {best_dice:.4f}")
            
        torch.save(model.state_dict(), LATEST_CHECKPOINT)

if __name__ == "__main__":
    main()