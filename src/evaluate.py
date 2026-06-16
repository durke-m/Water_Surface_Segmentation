import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage.morphology import skeletonize
from PIL import Image 

from dataset import WaterDataset, get_transforms
from model import DeepLab

# --- SETTINGS ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEST_IMG_DIR = "data/test/images"
TEST_MASK_DIR = "data/test/masks"
EVAL_SAVE_DIR = "evaluation_outputs" 
BATCH_SIZE = 1 
SIZE_THRESHOLD = 5000 

def calculate_iou(pred, target):
    intersection = np.logical_and(target, pred).sum()
    union = np.logical_or(target, pred).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union

def calculate_cldice(pred, target):
    if pred.sum() == 0 and target.sum() == 0:
        return 1.0
    
    pred_skel = skeletonize(pred > 0.5)
    target_skel = skeletonize(target > 0.5)
    
    t_prec = np.logical_and(pred_skel, target).sum() / (pred_skel.sum() + 1e-8)
    t_sens = np.logical_and(target_skel, pred).sum() / (target_skel.sum() + 1e-8)
    
    cl_dice = (2 * t_prec * t_sens) / (t_prec + t_sens + 1e-8)
    return cl_dice

def main():
    # 1. YOUR ABSOLUTE PATHS
    models_to_test = {
        "DeepLabV3_Best": "/home/bogdan/Desktop/is_projekat/verzije_za_dokumentaciju/deeplabv3/deeplab_best.pth",
        "DeepLabV3_Latest": "/home/bogdan/Desktop/is_projekat/verzije_za_dokumentaciju/deeplabv3/deeplab_latest.pth"
    }
    
    print(f"Loading test dataset from {TEST_IMG_DIR}...")
    test_dataset = WaterDataset(image_dir=TEST_IMG_DIR, mask_dir=TEST_MASK_DIR, transform=get_transforms(), is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- NEW: Extract sorted original filenames ---
    # We filter for common image extensions just in case there are hidden files like .DS_Store
    valid_exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    original_filenames = sorted([f for f in os.listdir(TEST_IMG_DIR) if f.lower().endswith(valid_exts)])
    
    print(f"Loading model architecture...")
    model = DeepLab(in_channels=3, out_channels=1).to(DEVICE)
    
    for model_name, weights_path in models_to_test.items():
        print("\n" + "="*40)
        print(f"  EVALUATING: {model_name}")
        print("="*40)

        if not os.path.exists(weights_path):
            print(f"ERROR: Could not find weights at {weights_path}. Skipping...")
            continue
            
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        model.eval()

        model_output_folder = os.path.join(EVAL_SAVE_DIR, model_name)
        os.makedirs(model_output_folder, exist_ok=True)

        total_dice = 0
        total_cldice = 0
        lake_ious = []
        canal_ious = []

        with torch.no_grad():
            for idx, (data, targets) in enumerate(tqdm(test_loader, desc=f"Testing {model_name}")):
                data = data.to(DEVICE)
                targets = targets.cpu().numpy().squeeze() 
                
                preds = torch.sigmoid(model(data))
                preds = (preds > 0.5).cpu().numpy().squeeze()
                
                # --- NEW: Filename generation ---
                # Get the original name (e.g., "lake_05.png")
                orig_name = original_filenames[idx]
                # Split it into "lake_05" and ".png"
                name_base, ext = os.path.splitext(orig_name)
                # Combine it into "lake_05_prediction.png"
                new_filename = f"{name_base}_prediction{ext}"
                # --------------------------------
                
                pred_image_array = (preds * 255).astype(np.uint8)
                pred_img = Image.fromarray(pred_image_array)
                
                save_path = os.path.join(model_output_folder, new_filename)
                pred_img.save(save_path)

                # 1. Overall Dice
                intersection = (preds * targets).sum()
                dice = (2. * intersection) / ((preds + targets).sum() + 1e-8)
                total_dice += dice
                
                # 2. Size-Stratified IoU
                area = targets.sum()
                iou = calculate_iou(preds, targets)
                
                if area > SIZE_THRESHOLD:
                    lake_ious.append(iou)
                elif area > 0: 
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

        print(f"\n--- {model_name} RESULTS ---")
        print(f"Overall Dice:  {avg_dice:.4f}")
        print(f"clDice (Topo): {avg_cldice:.4f}")
        print("-" * 30)
        print(f"Lake IoU:      {avg_lake_iou:.4f}  (N={len(lake_ious)})")
        print(f"Canal IoU:     {avg_canal_iou:.4f}  (N={len(canal_ious)})")
        print("="*40 + "\n")

if __name__ == "__main__":
    main()