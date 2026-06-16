import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import torchvision # NEW: For saving image grids

from dataset import WaterDataset, get_transforms
from model import DeepLab

LEARNING_RATE = 1e-4
BATCH_SIZE = 8       
NUM_EPOCHS = 100
START_EPOCH = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_IMG_DIR = "data/train/images"
TRAIN_MASK_DIR = "data/train/masks"
VAL_IMG_DIR = "data/val/images"
VAL_MASK_DIR = "data/val/masks"

class BCEDiceLoss(nn.Module):
    def __init__(self):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predictions, targets):
        # 1. Calculate standard pixel-wise BCE
        bce_loss = self.bce(predictions, targets)
        
        # 2. Calculate Dice Loss
        preds = torch.sigmoid(predictions)
        intersection = (preds * targets).sum()
        dice_score = (2. * intersection + 1e-8) / ((preds + targets).sum() + 1e-8)
        dice_loss = 1.0 - dice_score
        
        # 3. Combine them
        return bce_loss + dice_loss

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

# --- NEW: Visualization Function ---
def save_predictions_as_imgs(loader, model, epoch, folder="saved_images"):
    os.makedirs(folder, exist_ok=True)
    model.eval()
    
    for idx, (data, targets) in enumerate(loader):
        data = data.to(DEVICE)
        # FIX: Cast targets to float so save_image doesn't crash doing decimal math
        targets = targets.float().to(DEVICE) 
        
        with torch.no_grad():
            preds = torch.sigmoid(model(data))
            preds = (preds > 0.5).float()
        
        torchvision.utils.save_image(targets[:4], f"{folder}/epoch_{epoch}_true_masks.png")
        torchvision.utils.save_image(preds[:4], f"{folder}/epoch_{epoch}_predicted_masks.png")
        break

def main():
    print(f"Starting pipeline on {DEVICE}...")

    SAVE_DIR = "/content/drive/MyDrive/IS_Project_Models" 
    LOAD_MODEL = True
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    LATEST_CHECKPOINT = os.path.join(SAVE_DIR, "deeplab_latest.pth")
    BEST_CHECKPOINT = os.path.join(SAVE_DIR, "deeplab_best.pth")

    model = DeepLab(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # =====================================================================
    # NEW CODE PART 1: We define the scheduler right after the optimizer
    # =====================================================================
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    if LOAD_MODEL and os.path.exists(LATEST_CHECKPOINT):
        print("=> Loading saved checkpoint...")
        model.load_state_dict(torch.load(LATEST_CHECKPOINT, map_location=DEVICE))
        print("=> Checkpoint loaded successfully! Resuming training.")

    train_dataset = WaterDataset(image_dir=TRAIN_IMG_DIR, mask_dir=TRAIN_MASK_DIR, transform=get_transforms(), is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    val_dataset = WaterDataset(image_dir=VAL_IMG_DIR, mask_dir=VAL_MASK_DIR, transform=get_transforms(), is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    best_dice = 0.0

    for epoch in range(START_EPOCH, NUM_EPOCHS):
        print(f"\n--- Epoch [{epoch+1}/{NUM_EPOCHS}] ---")
        
        train_loss = train_fn(train_loader, model, optimizer, loss_fn)
        val_loss, val_dice = check_validation(val_loader, model, loss_fn)
        
        # =====================================================================
        # NEW CODE PART 2: We tell the scheduler to step using the val_loss
        # =====================================================================
        scheduler.step(val_loss)
        
        # Save our visual proof!
        # In your epoch loop:
        save_predictions_as_imgs(val_loader, model, epoch+1, folder="saved_images_deeplab_part2")
            
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), BEST_CHECKPOINT)
            print(f"=> Saved new BEST model checkpoint to Drive with Dice: {best_dice:.4f}")
            
        torch.save(model.state_dict(), LATEST_CHECKPOINT)

        # NEW: The Auto-Logger!
        with open("deeplab_training_log.txt", "a") as f:
            f.write(f"{epoch+1},{val_loss:.4f},{val_dice:.4f}\n")

if __name__ == "__main__":
    main()