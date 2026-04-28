import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from pathlib import Path
from scipy.spatial.distance import mahalanobis
from scipy.ndimage import gaussian_filter
import pickle
from tqdm import tqdm
import os

class ResNetFeatureExtractor(torch.nn.Module):
    """
    Extract multi-scale features from ResNet18.
    
    PaDiM uses features from 3 different layers to capture
    both low-level (texture) and high-level (semantic) information.
    """
    def __init__(self):
        super().__init__()
        
        # Load pre-trained ResNet18
        resnet18 = models.resnet18(pretrained=True)
        
        # We'll extract features from 3 layers:
        # - layer1: 64 channels, large spatial size (low-level features)
        # - layer2: 128 channels, medium spatial size
        # - layer3: 256 channels, smaller spatial size (high-level features)
        
        self.layer1 = torch.nn.Sequential(
            resnet18.conv1,
            resnet18.bn1,
            resnet18.relu,
            resnet18.maxpool,
            resnet18.layer1
        )
        
        self.layer2 = resnet18.layer2
        self.layer3 = resnet18.layer3
        
        # Freeze all parameters (we don't train, just extract features)
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        """
        Extract features from 3 layers.
        
        Input: x [batch, 3, 256, 256]
        Output: features [batch, 448, H, W] where 448 = 64+128+256
        """
        # Layer 1: [batch, 64, 64, 64]
        feat1 = self.layer1(x)
        
        # Layer 2: [batch, 128, 32, 32]
        feat2 = self.layer2(feat1)
        
        # Layer 3: [batch, 256, 16, 16]
        feat3 = self.layer3(feat2)
        
        # Upsample all features to the same spatial size (layer3's size)
        # This allows us to concatenate them
        feat1_resized = F.adaptive_avg_pool2d(feat1, feat3.shape[-2:])
        feat2_resized = F.adaptive_avg_pool2d(feat2, feat3.shape[-2:])
        
        # Concatenate along channel dimension
        # [batch, 64+128+256, 16, 16] = [batch, 448, 16, 16]
        features = torch.cat([feat1_resized, feat2_resized, feat3], dim=1)
        
        return features


class MVTecDataset(Dataset):
    """MVTec dataset for PaDiM"""
    def __init__(self, root_dir, category, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        self.samples = []
        
        if split == 'train':
            # Training: only 'good' images
            train_dir = self.root_dir / category / 'train' / 'good'
            for img_path in sorted(train_dir.glob('*.png')):
                self.samples.append((img_path, 'good', img_path.stem))
        
        elif split == 'test':
            # Testing: all defect types
            test_dir = self.root_dir / category / 'test'
            for defect_folder in sorted(test_dir.iterdir()):
                if defect_folder.is_dir():
                    for img_path in sorted(defect_folder.glob('*.png')):
                        self.samples.append((img_path, defect_folder.name, img_path.stem))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, defect_type, img_name = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        original_size = image.size
        
        if self.transform:
            image = self.transform(image)
        
        return image, defect_type, img_name, original_size


def train_padim(feature_extractor, train_loader, device):
    """
    Training phase: Compute mean and covariance for each spatial location.
    
    For each pixel position (i,j), we collect features from all training images
    and compute a multivariate Gaussian distribution.
    
    Returns:
        mean: [448, H, W] - mean feature vector at each location
        cov_inv: [H, W, 448, 448] - inverse covariance at each location
    """
    feature_extractor.eval()
    
    # Collect all features from training set
    train_features = []
    
    print("Extracting features from training images...")
    with torch.no_grad():
        for images, _, _, _ in tqdm(train_loader):
            images = images.to(device)
            features = feature_extractor(images)
            train_features.append(features.cpu())
    
    # Concatenate all features: [num_train_images, 448, H, W]
    train_features = torch.cat(train_features, dim=0)
    
    print(f"Training features shape: {train_features.shape}")
    
    # Compute mean and covariance for each spatial location
    # mean: [448, H, W]
    # cov: [H, W, 448, 448]
    
    _, C, H, W = train_features.shape
    
    # Reshape to [num_images, H, W, C] for easier processing
    train_features = train_features.permute(0, 2, 3, 1)  # [N, H, W, 448]
    
    print("Computing mean and covariance...")
    
    # Initialize
    mean = torch.zeros(H, W, C)
    cov = torch.zeros(H, W, C, C)
    
    # For each spatial location
    for i in range(H):
        for j in range(W):
            # Get features at this location from all training images
            # Shape: [num_train_images, 448]
            features_at_location = train_features[:, i, j, :]
            
            # Compute mean: [448]
            mean[i, j] = features_at_location.mean(dim=0)
            
            # Compute covariance: [448, 448]
            # Add small epsilon for numerical stability
            cov[i, j] = torch.cov(features_at_location.T) + 0.01 * torch.eye(C)
    
    print("Computing inverse covariance matrices...")
    
    # Compute inverse covariance for Mahalanobis distance
    cov_inv = torch.zeros(H, W, C, C)
    for i in range(H):
        for j in range(W):
            cov_inv[i, j] = torch.linalg.inv(cov[i, j])
    
    # Convert to proper shape for storage
    mean = mean.permute(2, 0, 1)  # [448, H, W]
    
    return mean, cov_inv


def test_padim(feature_extractor, test_loader, mean, cov_inv, device):
    """
    Testing phase: Compute Mahalanobis distance for each pixel.
    
    For each test image, extract features and compute how far each pixel
    is from the learned Gaussian distribution.
    
    Returns:
        anomaly_maps: List of anomaly score maps
        labels: List of ground truth labels (0=good, 1=defect)
    """
    feature_extractor.eval()
    
    anomaly_maps = []
    labels = []
    
    mean = mean.to(device)
    cov_inv = cov_inv.to(device)
    
    _, H, W = mean.shape
    C = mean.shape[0]
    
    print("Computing anomaly scores for test images...")
    with torch.no_grad():
        for images, defect_types, _, _ in tqdm(test_loader):
            images = images.to(device)
            
            # Extract features: [1, 448, H, W]
            features = feature_extractor(images)
            
            # Compute Mahalanobis distance for each pixel
            anomaly_map = torch.zeros(H, W).to(device)
            
            for i in range(H):
                for j in range(W):
                    # Feature at this location: [448]
                    feat = features[0, :, i, j]
                    
                    # Mean at this location: [448]
                    mu = mean[:, i, j]
                    
                    # Covariance inverse at this location: [448, 448]
                    cov_i = cov_inv[i, j]
                    
                    # Mahalanobis distance: sqrt((x-mu)^T * Sigma^-1 * (x-mu))
                    diff = feat - mu
                    dist = torch.sqrt(diff @ cov_i @ diff)
                    
                    anomaly_map[i, j] = dist
            
            anomaly_maps.append(anomaly_map.cpu().numpy())
            
            # Label: 0 if good, 1 if defect
            label = 0 if defect_types[0] == 'good' else 1
            labels.append(label)
    
    return anomaly_maps, labels


def save_anomaly_maps_for_eval(feature_extractor, test_loader, mean, cov_inv, 
                                category, output_dir, device):
    """
    Generate and save anomaly maps in MVTec evaluation format.
    """
    import tifffile as tiff
    from scipy.ndimage import zoom
    
    feature_extractor.eval()
    output_path = Path(output_dir) / category / 'test'
    
    mean = mean.to(device)
    cov_inv = cov_inv.to(device)
    
    _, H, W = mean.shape
    
    print(f"Generating anomaly maps for {category}...")
    with torch.no_grad():
        for images, defect_types, img_names, original_sizes in tqdm(test_loader):
            images = images.to(device)
            features = feature_extractor(images)
            
            # Compute anomaly map
            anomaly_map = torch.zeros(H, W).to(device)
            
            for i in range(H):
                for j in range(W):
                    feat = features[0, :, i, j]
                    mu = mean[:, i, j]
                    cov_i = cov_inv[i, j]
                    diff = feat - mu
                    dist = torch.sqrt(diff @ cov_i @ diff)
                    anomaly_map[i, j] = dist
            
            anomaly_map = anomaly_map.cpu().numpy()
            
            # Resize to original image size
            original_width, original_height = original_sizes[0].item(), original_sizes[1].item()
            zoom_y = original_height / anomaly_map.shape[0]
            zoom_x = original_width / anomaly_map.shape[1]
            anomaly_map_resized = zoom(anomaly_map, (zoom_y, zoom_x), order=1)
            
            # Apply Gaussian smoothing
            anomaly_map_resized = gaussian_filter(anomaly_map_resized, sigma=4)
            
            # Save
            defect_type = defect_types[0]
            img_name = img_names[0]
            save_dir = output_path / defect_type
            save_dir.mkdir(parents=True, exist_ok=True)
            
            save_path = save_dir / f"{img_name}.tiff"
            tiff.imwrite(str(save_path), anomaly_map_resized.astype(np.float32))
    
    print(f"Saved anomaly maps to: {output_path}")


def main():
    """Main training and evaluation pipeline"""
    
    # Configuration
    data_path = os.path.expanduser("~/mvtec_project/mvtec_anomaly_detection/")
    categories = [
    # Textures (5)
    'carpet', 'grid', 'leather', 'tile', 'wood',
    # Objects (10)
    'bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut',
    'pill', 'screw', 'toothbrush', 'transistor', 'zipper'
    ]
    batch_size = 32  # Can use larger batch for feature extraction
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Image preprocessing (same as ResNet training)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create feature extractor
    feature_extractor = ResNetFeatureExtractor().to(device)
    
    # Process each category
    for category in categories:
        print(f"\n{'='*60}")
        print(f"Processing category: {category.upper()}")
        print(f"{'='*60}")
        
        # Load datasets
        train_dataset = MVTecDataset(data_path, category, 'train', transform)
        test_dataset = MVTecDataset(data_path, category, 'test', transform)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                 shuffle=False, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=1, 
                                shuffle=False, num_workers=4)
        
        print(f"Training images: {len(train_dataset)}")
        print(f"Test images: {len(test_dataset)}")
        
        # Train PaDiM (compute statistics)
        mean, cov_inv = train_padim(feature_extractor, train_loader, device)
        
        # Save model
        model_path = f"padim_{category}_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump({'mean': mean, 'cov_inv': cov_inv}, f)
        print(f"Saved model to {model_path}")
        
        # Generate anomaly maps for MVTec evaluation
        save_anomaly_maps_for_eval(
            feature_extractor, test_loader, mean, cov_inv,
            category, 'padim_anomaly_maps', device
        )
    
    print(f"\n{'='*60}")
    print("DONE! PaDiM training and anomaly map generation complete.")
    print(f"{'='*60}")
    print("\nNext steps:")
    print("python3.9 evaluate_experiment.py \\")
    print("    --dataset_base_dir ~/mvtec_project/mvtec_anomaly_detection/ \\")
    print("    --anomaly_maps_dir padim_anomaly_maps/ \\")
    print("    --output_dir padim_metrics/ \\")
    print("    --evaluated_objects bottle cable carpet")


if __name__ == "__main__":
    main()



"""
===============================================================================
COMPLETE QUESTIONS & ANSWERS - PaDiM.py
Understanding PaDiM: Patch-wise Anomaly Detection using Pre-trained Features
===============================================================================

ARCHITECTURE & FEATURES:
------------------------
Q: What is resnet18.bn1?
A: Batch Normalization layer that normalizes activations to mean=0, std=1 after conv1.
   Helps training stability. ResNet structure: conv1 → bn1 → relu → maxpool → layer1

Q: What does feat3.shape[-2:] mean?
A: Negative indexing from end of shape tuple.
   feat3.shape = [batch, channels, height, width]
                 [  0  ,    1    ,   2   ,   3  ]  ← positive indices
                 [ -4  ,   -3    ,  -2   ,  -1  ]  ← negative indices
   feat3.shape[-2:] = [height, width] (last 2 dimensions)

Q: Why concatenate at dim=1?
A: Stack along channel dimension to combine multi-scale features:
   feat1_resized: [batch, 64,  16, 16]
   feat2_resized: [batch, 128, 16, 16]
   feat3:         [batch, 256, 16, 16]
                         ↑ dim=1
   Result: [batch, 448, 16, 16] where 448 = 64+128+256

Q: Does transform convert to RGB?
A: No, image already RGB from .convert('RGB'). Transform does:
   - Resize((256, 256))
   - ToTensor() → PIL Image to [0,1] tensor
   - Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) for ResNet

Q: What is feature_extractor.eval()?
A: Sets model to evaluation mode:
   - Disables dropout (if any)
   - Batch normalization uses running stats instead of batch stats
   - Tells PyTorch "don't track gradients for training"

TRAINING & DATA:
---------------
Q: Why two _ in for loop: for images, _, _, _ in tqdm(train_loader)?
A: Dataset returns 4 items: (image, defect_type, img_name, original_size)
   We only need images, so use _ (throwaway variable) for the rest.

Q: What is tqdm?
A: Progress bar library that shows: [████████░░] 80% 40/50 [00:30<00:07, 1.2it/s]

Q: What is device parameter?
A: Where computation happens:
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                          ↑ GPU                                    ↑ CPU
   images.to(device) moves data to GPU for faster processing

Q: Why use .cpu()?
A: Move features from GPU back to CPU memory!
   - GPU memory is limited (A100 has 40GB)
   - Collecting features from ALL training images (could be 1000s)
   - Store in CPU RAM (Sol has 16GB)
   - Only keep current batch on GPU to avoid memory overflow

Q: What does _ mean in unpacking: _, C, H, W = train_features.shape?
A: Throwaway variable for batch dimension we don't need:
   train_features.shape = [num_images, 448, 16, 16]
                          [    _    ,  C ,  H ,  W ]
   We only care about C=448, H=16, W=16

TENSOR OPERATIONS:
-----------------
Q: What does permute do?
A: Reorders dimensions (like rotating a Rubik's cube):
   Before: [N, C, H, W] = [200, 448, 16, 16]
   permute(0, 2, 3, 1) means:
   - Position 0 (N=200) → stays at position 0
   - Position 2 (H=16) → moves to position 1
   - Position 3 (W=16) → moves to position 2
   - Position 1 (C=448) → moves to position 3
   After: [N, H, W, C] = [200, 16, 16, 448]

Q: What are N, H, W, 448 in permuted shape?
A: Before permute: [200, 448, 16, 16]
   - 200 images × 448 feature maps × 16×16 spatial
   After permute: [200, 16, 16, 448]
   - 200 images × 16×16 grid × 448-dim vectors at each grid cell
   Makes it easier to access "all images at position (i,j)": features[:, i, j, :]

Q: Why initialize with zeros: mean = torch.zeros(H, W, C)?
A: Create empty tensors before filling with computed values in loop.
   Like declaring variables before using them.
   Will fill these with actual mean/covariance calculations.

Q: Why mean(dim=0)?
A: Average across the image dimension:
   features_at_location.shape = [200, 448]
                                 ↑     ↑
                               dim=0  dim=1
   mean(dim=0) = average across 200 images
   Result: [448] - average feature vector at this location

Q: What is torch.eye(C)?
A: Identity matrix (diagonal of 1s):
   torch.eye(3) = [[1, 0, 0],
                   [0, 1, 0],
                   [0, 0, 1]]
   Used for numerical stability/regularization.

Q: Why add 0.01 * torch.eye(C) to covariance?
A: Regularization for numerical stability!
   cov[i,j] = torch.cov(...) + 0.01 * torch.eye(C)
   - Covariance matrix might be singular (not invertible)
   - Adding small value to diagonal ensures it's invertible
   - Prevents numerical errors when computing inverse

Q: What is mean.permute(2, 0, 1)?
A: Reorder dimensions to PyTorch convention (channels first):
   Before: [H, W, C] = [16, 16, 448]
   After:  [C, H, W] = [448, 16, 16]
   PyTorch prefers [channels, height, width] format

Q: What is C = mean.shape[0]?
A: Extract number of channels from mean tensor:
   mean.shape = [448, 16, 16]
                [ C ,  H,  W ]
   C = 448 (number of feature channels)

INDEXING & MATH:
---------------
Q: What does features[0, :, i, j] mean? Why : in middle?
A: Indexing a 4D tensor:
   features.shape = [batch, channels, height, width]
                    [  1  ,   448   ,   16  ,  16  ]
   features[0, :, i, j] means:
   [0]   - First image in batch (only 1 during testing)
   [:]   - ALL channels (all 448 features) ← this is the : you asked about
   [i]   - Height position i
   [j]   - Width position j
   Result: Vector of 448 features at pixel (i,j)
   
   : means "take all elements in this dimension" (Python slicing)

Q: Why @ instead of *?
A: @ = matrix multiplication, * = element-wise multiplication
   Mahalanobis distance formula: sqrt((x-μ)ᵀ Σ⁻¹ (x-μ))
   
   diff = [448]        (vector)
   cov_i = [448, 448]  (matrix)
   
   diff @ cov_i @ diff:
   Step 1: diff @ cov_i → [448] @ [448,448] = [448]
   Step 2: result @ diff → [448] @ [448] = scalar
   
   This is proper matrix multiplication for Mahalanobis distance.
   Using * would give element-wise multiplication (wrong formula).

ANOMALY MAP PROCESSING:
-----------------------
Q: What are zoom_y and zoom_x?
A: Scaling factors to resize anomaly map back to original image size:
   Example:
   - Original image: 900×900 pixels (MVTec images vary)
   - Anomaly map from PaDiM: 16×16 (from ResNet features)
   
   zoom_y = 900 / 16 = 56.25  (stretch height by 56.25x)
   zoom_x = 900 / 16 = 56.25  (stretch width by 56.25x)
   
   Then: anomaly_map_resized = zoom(anomaly_map, (zoom_y, zoom_x))
   Result: 16×16 → 900×900 to match original for visualization/evaluation

Q: Why Gaussian smoothing with sigma=4?
A: Blur anomaly map to smooth out noise and improve robustness:
   
   Before smoothing (noisy):
   [0.1, 0.3, 8.5, 0.2, 0.1]  ← sharp spikes might be noise
   [0.2, 0.1, 9.2, 0.3, 0.2]
   
   After smoothing (sigma=4):
   [0.2, 1.5, 4.2, 1.3, 0.2]  ← smooth gradients
   [0.3, 2.1, 5.8, 1.8, 0.3]
   
   Benefits:
   1. Reduces false positives from random noise
   2. Makes defect regions more continuous (defects aren't just 1 pixel!)
   3. Better matches human perception
   
   sigma=4 empirically chosen (not too weak, not too strong)
   Could try sigma=2,4,6,8 in ablation study

Q: What does gaussian_filter do?
A: Averages each pixel with its neighbors using Gaussian kernel.
   Creates smooth gradients instead of sharp edges.
   Higher sigma = more blur/smoothing.

DATASET:
--------
Q: Why only 3 categories: ['bottle', 'cable', 'carpet']?
A: Practical reasons:
   1. Time/compute constraints on Sol
   2. Representative sample:
      - bottle = object with smooth surface
      - cable = flexible object
      - carpet = texture
   3. Proof of concept before scaling up
   
   MVTec has 15 categories total:
   - Textures (5): carpet, grid, leather, tile, wood
   - Objects (10): bottle, cable, capsule, hazelnut, metal_nut,
                   pill, screw, toothbrush, transistor, zipper

Q: Should we test more categories?
A: For class project: 3 is sufficient if deeply analyzed
   For better results: 5-10 categories shows robustness
   For publication: all 15 like PaDiM paper
   Focus on quality over quantity!

DETAILED CLARIFICATIONS:
------------------------
Q: How does permute(0,2,3,1) turn [200,448,16,16] into [200,16,16,448]?
A: Step-by-step dimension reordering:
   
   Original positions:  [0,   1,   2,  3  ]
   Original shape:      [N,   C,   H,  W  ]
   Original values:     [200, 448, 16, 16 ]
                         ↓    ↓    ↓   ↓
   permute(0,2,3,1):   [0,   2,   3,  1  ]  ← new positions for old dims
                         ↓    ↓    ↓   ↓
   New shape:           [N,   H,   W,  C  ]
   New values:          [200, 16,  16, 448]
   
   Before: 200 images × 448 feature maps × 16×16 spatial
   After: 200 images × 16×16 grid × 448-dim vector per grid cell

Q: What are 200 and 448 in features_at_location = [200, 448]?
A: Concrete example at pixel position (5,7):
   
   features_at_location = train_features[:, 5, 7, :]
   
   The 200:
   - 200 different training images (e.g., 200 good bottles)
   - Each image contributes one 448-dim feature vector at position (5,7)
   - 200 examples of "what pixel (5,7) looks like in normal images"
   
   The 448:
   - 448 feature dimensions (64+128+256 from ResNet layers)
   - Describes texture, patterns, shapes at that pixel
   
   Visual:
   Image 0:   [0.23, -0.15, 0.87, ..., 0.45]  ← 448 features at (5,7)
   Image 1:   [0.19, -0.12, 0.91, ..., 0.43]
   Image 2:   [0.25, -0.18, 0.84, ..., 0.48]
   ...
   Image 199: [0.21, -0.14, 0.88, ..., 0.46]
   
   ↑          ↑
   200 rows   448 numbers per row

Q: What does mean(dim=0) compute on [200, 448]?
A: Averages DOWN the 200 images (across rows):
   
   features_at_location = [200, 448]
                           ↓     ↓
                         dim=0  dim=1
   
   mean(dim=0) → [448]
   
   Result: One average feature vector representing typical normal appearance
   
   Example:
   mean[5,7] = [avg of 200 samples for feature_0,
                avg of 200 samples for feature_1,
                ...
                avg of 200 samples for feature_447]
   
   This becomes the statistical template for detecting anomalies!

KEY CONCEPTS SUMMARY:
--------------------
1. Why pre-trained ResNet?
   - Already knows features from ImageNet
   - No training needed (transfer learning)
   - Saves time and improves accuracy

2. Why freeze parameters (requires_grad=False)?
   - Not training ResNet, just using it
   - Saves memory and computation
   - Prevents modifying pre-trained weights

3. Why multi-scale features (layer1+layer2+layer3)?
   - Layer1 (64 channels): Low-level (texture, edges)
   - Layer2 (128 channels): Mid-level (patterns)
   - Layer3 (256 channels): High-level (object parts)
   - Combined = rich representation

4. Why Mahalanobis distance instead of Euclidean?
   - Accounts for feature correlations
   - Accounts for natural variation
   - If feature A varies a lot naturally, small differences are OK
   - If feature B never varies, small differences are anomalies

5. Why add 0.01*eye (regularization)?
   - Ensures covariance matrix is invertible
   - Numerical stability
   - Prevents errors during matrix inversion

6. Overall PaDiM workflow:
   TRAINING:
   1. Extract features from all training images (normal only)
   2. For each pixel position, compute mean and covariance
   3. Save these statistics (no training, just statistics!)
   
   TESTING:
   1. Extract features from test image
   2. For each pixel, compute Mahalanobis distance from learned distribution
   3. Large distance = ANOMALY
   4. Resize and smooth anomaly map
   
   Result: Pixel-level anomaly heatmap!

WHY PADIM WORKS BETTER THAN VAE:
--------------------------------
1. No reconstruction needed (VAE can accidentally rebuild defects)
2. Pre-trained features (VAE learns from scratch with limited data)
3. Pixel-level precision (VAE has global latent code)
4. No training required (VAE needs 10+ epochs)
5. Statistical modeling per pixel (VAE global reconstruction error)
"""