import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from dataset import WaterDataset, get_transforms
from model import UNet

# --- HYPERPARAMETERS ---
LEARNING_RATE = 1e-4
BATCH_SIZE = 8       
NUM_EPOCHS = 10      # Kept at 10 for our sanity check
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- DIRECTORIES ---
TRAIN_IMG_DIR = "data/train/images"
TRAIN_MASK_DIR = "data/train/masks"
VAL_IMG_DIR = "data/val/images"
VAL_MASK_DIR = "data/val/masks"

def train_fn(loader, model, optimizer, loss_fn):
    model.train() 
    loop = tqdm(loader, desc="Training")
    mean_loss = 0
    
    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(DEVICE)
        targets = targets.float().to(DEVICE)

        predictions = model(data)
        loss = loss_fn(predictions, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        mean_loss += loss.item()
        loop.set_postfix(loss=loss.item())
        
    return mean_loss / len(loader)

def check_validation(loader, model, loss_fn):
    """Evaluates the model on unseen data and calculates the Dice Coefficient."""
    model.eval() 
    val_loss = 0
    dice_score = 0
    
    with torch.no_grad(): 
        for data, targets in loader:
            data = data.to(DEVICE)
            targets = targets.to(DEVICE)
            
            predictions = model(data)
            val_loss += loss_fn(predictions, targets.float()).item()
            
            preds = torch.sigmoid(predictions)
            preds = (preds > 0.5).float()
            
            intersection = (preds * targets).sum()
            dice_score += (2. * intersection) / ((preds + targets).sum() + 1e-8)
            
    mean_loss = val_loss / len(loader)
    mean_dice = dice_score / len(loader)
    
    print(f"Validation Loss: {mean_loss:.4f} | Validation Dice Score: {mean_dice:.4f}")
    return mean_loss, mean_dice

def main():
    print(f"Starting pipeline on {DEVICE}...")

    # Google Drive Save Path
    SAVE_DIR = "/content/drive/MyDrive/IS_Project_Models" 
    LOAD_MODEL = False 
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    LATEST_CHECKPOINT = os.path.join(SAVE_DIR, "unet_baseline_latest.pth")
    BEST_CHECKPOINT = os.path.join(SAVE_DIR, "unet_baseline_best.pth")

    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    if LOAD_MODEL and os.path.exists(LATEST_CHECKPOINT):
        print("=> Loading saved checkpoint...")
        model.load_state_dict(torch.load(LATEST_CHECKPOINT, map_location=DEVICE))
        print("=> Checkpoint loaded successfully! Resuming training.")

    # Data Loaders
    train_dataset = WaterDataset(image_dir=TRAIN_IMG_DIR, mask_dir=TRAIN_MASK_DIR, transform=get_transforms(), is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    val_dataset = WaterDataset(image_dir=VAL_IMG_DIR, mask_dir=VAL_MASK_DIR, transform=get_transforms(), is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    best_dice = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch [{epoch+1}/{NUM_EPOCHS}] ---")
        
        train_loss = train_fn(train_loader, model, optimizer, loss_fn)
        val_loss, val_dice = check_validation(val_loader, model, loss_fn)
        
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), BEST_CHECKPOINT)
            print(f"=> Saved new BEST model checkpoint to Drive with Dice: {best_dice:.4f}")
            
        torch.save(model.state_dict(), LATEST_CHECKPOINT)

if __name__ == "__main__":
    main()