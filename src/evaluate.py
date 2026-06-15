import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from skimage.morphology import skeletonize

from dataset import WaterDataset, get_transforms
from model import UNet 

# --- SETTINGS ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEST_IMG_DIR = "data/test/images"
TEST_MASK_DIR = "data/test/masks"
BATCH_SIZE = 1 # MUST be 1 for accurate per-image topological metrics
SIZE_THRESHOLD = 5000 # Pixels: Below this is a "Canal", above is a "Lake"

def calculate_iou(pred, target):
    """Calculates standard Intersection over Union."""
    intersection = np.logical_and(target, pred).sum()
    union = np.logical_or(target, pred).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union

def calculate_cldice(pred, target):
    """Calculates Centerline Dice for topological accuracy."""
    if pred.sum() == 0 and target.sum() == 0:
        return 1.0
    
    # Extract the skeleton of the shapes
    pred_skel = skeletonize(pred > 0.5)
    target_skel = skeletonize(target > 0.5)
    
    # Calculate precision and sensitivity of the skeletons
    t_prec = np.logical_and(pred_skel, target).sum() / (pred_skel.sum() + 1e-8)
    t_sens = np.logical_and(target_skel, pred).sum() / (target_skel.sum() + 1e-8)
    
    cl_dice = (2 * t_prec * t_sens) / (t_prec + t_sens + 1e-8)
    return cl_dice

def main():
    # --- MODEL SELECTION ---
    # Change this path to point to whichever model you are currently testing
    WEIGHTS_PATH = "saved_models/attention_unet_best.pth" 
    
    print(f"Loading test dataset from {TEST_IMG_DIR}...")
    test_dataset = WaterDataset(image_dir=TEST_IMG_DIR, mask_dir=TEST_MASK_DIR, transform=get_transforms(), is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Loading model architecture...")
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    
    if not os.path.exists(WEIGHTS_PATH):
        print(f"ERROR: Could not find weights at {WEIGHTS_PATH}")
        return
        
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    model.eval()

    total_dice = 0
    total_cldice = 0
    lake_ious = []
    canal_ious = []

    print(f"Evaluating on {DEVICE}...")
    with torch.no_grad():
        for data, targets in tqdm(test_loader, desc="Testing"):
            data = data.to(DEVICE)
            targets = targets.cpu().numpy().squeeze() 
            
            preds = torch.sigmoid(model(data))
            preds = (preds > 0.5).cpu().numpy().squeeze()
            
            # 1. Overall Dice
            intersection = (preds * targets).sum()
            dice = (2. * intersection) / ((preds + targets).sum() + 1e-8)
            total_dice += dice
            
            # 2. Size-Stratified IoU
            area = targets.sum()
            iou = calculate_iou(preds, targets)
            
            if area > SIZE_THRESHOLD:
                lake_ious.append(iou)
            elif area > 0: # Only count canals if there is actually water in the image
                canal_ious.append(iou)
                
            # 3. Centerline Dice (clDice)
            cldice = calculate_cldice(preds, targets)
            total_cldice += cldice

    # Calculate Final Averages
    num_images = len(test_loader)
    avg_dice = total_dice / num_images
    avg_cldice = total_cldice / num_images
    avg_lake_iou = np.mean(lake_ious) if lake_ious else 0
    avg_canal_iou = np.mean(canal_ious) if canal_ious else 0

    print("\n" + "="*30)
    print("      FINAL TEST RESULTS")
    print("="*30)
    print(f"Overall Dice:  {avg_dice:.4f}")
    print(f"clDice (Topo): {avg_cldice:.4f}")
    print("-" * 30)
    print(f"Lake IoU:      {avg_lake_iou:.4f}  (N={len(lake_ious)})")
    print(f"Canal IoU:     {avg_canal_iou:.4f}  (N={len(canal_ious)})")
    print("="*30 + "\n")

if __name__ == "__main__":
    main()