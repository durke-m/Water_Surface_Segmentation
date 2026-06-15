import os
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class WaterDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, is_train=False):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.is_train = is_train
        
        # Sort files to ensure images and masks line up perfectly
        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))

    def __len__(self):
        # If it's the training set, multiply the dataset size by 4 
        # (1 original + 3 rotations). Otherwise, keep the original count.
        if self.is_train:
            return len(self.images) * 4
        return len(self.images)

    def __getitem__(self, idx):
        # Figure out which actual file to open, and which rotation to apply
        if self.is_train:
            file_idx = idx // 4    # Example: idx 3 // 4 = file 0
            rot_state = idx % 4    # Example: idx 3 % 4 = rotation state 3
        else:
            file_idx = idx
            rot_state = 0          # No rotation for validation/test sets

        img_path = os.path.join(self.image_dir, self.images[file_idx])
        mask_path = os.path.join(self.mask_dir, self.masks[file_idx])

        # Load image (convert BGR to RGB) and mask (grayscale)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = mask / 255.0 # Normalize mask to 0.0 and 1.0

        # Apply the exact deterministic rotations using OpenCV
        if rot_state == 1:   # 90 degrees clockwise
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
        elif rot_state == 2: # 180 degrees
            image = cv2.rotate(image, cv2.ROTATE_180)
            mask = cv2.rotate(mask, cv2.ROTATE_180)
        elif rot_state == 3: # 270 degrees (90 degrees counter-clockwise)
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            mask = cv2.rotate(mask, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # Apply Albumentations for the standard resizing and normalization
        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        # Add explicit channel dimension for PyTorch [1, H, W]
        mask = torch.unsqueeze(mask, 0)

        return image, mask

def get_transforms():
    """
    Since we handle rotations manually in the Dataset class, 
    Albumentations only needs to handle Resizing, Normalizing, and Tensor conversion.
    """
    return A.Compose([
        A.Resize(256, 256), # Change this if your models require a different input size
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])