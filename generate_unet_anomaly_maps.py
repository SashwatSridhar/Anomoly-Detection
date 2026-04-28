import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from pathlib import Path
import numpy as np
import tifffile as tiff
from tqdm import tqdm
from scipy.ndimage import zoom

# Import your UNetVAE class
class UNetVAE(nn.Module):
    """U-Net VAE - same as in your training script"""
    def __init__(self):
        super().__init__()
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.MaxPool2d(2)
        
        # Latent
        self.fc_mu = nn.Linear(128 * 32 * 32, 256)
        self.fc_logvar = nn.Linear(128 * 32 * 32, 256)
        self.fc_decode = nn.Linear(256, 128 * 32 * 32)
        
        # Decoder
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2),
            nn.ReLU()
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2),
            nn.ReLU()
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2),
            nn.ReLU()
        )
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
    
    def encode_to_latent(self, x):
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        e3 = self.enc3(p2)
        p3 = self.pool(e3)
        
        # Latent
        mu, logvar = self.encode_to_latent(p3)
        z = self.reparameterize(mu, logvar)
        
        # Decoder
        z_decoded = self.fc_decode(z)
        z_decoded = z_decoded.view(-1, 128, 32, 32)
        
        d1 = self.dec1(z_decoded)
        d1 = torch.cat([d1, e3], dim=1)
        d2 = self.dec2(d1)
        d2 = torch.cat([d2, e2], dim=1)
        d3 = self.dec3(d2)
        d3 = torch.cat([d3, e1], dim=1)
        d4 = self.dec4(d3)
        
        return d4, mu, logvar


class MVTecDataset(Dataset):
    """MVTec dataset that returns image paths for saving anomaly maps"""
    def __init__(self, root_dir, category, split='test', transform=None):
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        self.samples = []  # Store (image_path, defect_type, image_name)
        
        if split == 'test':
            test_dir = self.root_dir / category / 'test'
            for defect_folder in sorted(test_dir.iterdir()):
                if defect_folder.is_dir():
                    for img_path in sorted(defect_folder.glob('*.png')):
                        # Store path, defect type, and image name
                        self.samples.append((
                            img_path,
                            defect_folder.name,
                            img_path.stem  # filename without extension
                        ))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, defect_type, img_name = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        original_size = image.size  # (width, height)
        
        if self.transform:
            image = self.transform(image)
        
        return image, defect_type, img_name, original_size


def generate_anomaly_maps(model, category, data_path, output_base_dir, device):
    """
    Generate pixel-level anomaly maps for MVTec evaluation.
    
    Args:
        model: Trained UNetVAE model
        category: Product category (e.g., 'bottle')
        data_path: Path to MVTec dataset
        output_base_dir: Where to save anomaly maps
        device: cuda or cpu
    """
    model.eval()
    
    # Output directory structure: output_base_dir/category/test/defect_type/
    output_dir = Path(output_base_dir) / category / 'test'
    
    # Transform for inference
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    # Load test dataset
    test_dataset = MVTecDataset(
        root_dir=data_path,
        category=category,
        split='test',
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # Process one image at a time
        shuffle=False,
        num_workers=0
    )
    
    print(f"\nGenerating anomaly maps for {category}...")
    print(f"Total test images: {len(test_dataset)}")
    
    with torch.no_grad():
        for images, defect_types, img_names, original_sizes in tqdm(test_loader):
            images = images.to(device)
            
            # Forward pass
            recon, _, _ = model(images)
            
            # Compute pixel-wise reconstruction error (L1 distance)
            # Shape: [1, 3, 256, 256]
            error = torch.abs(recon - images)
            
            # Average across RGB channels to get single-channel anomaly map
            # Shape: [1, 1, 256, 256]
            anomaly_map = error.mean(dim=1, keepdim=True)
            
            # Remove batch dimension: [256, 256]
            anomaly_map = anomaly_map.squeeze().cpu().numpy()
            
            # Resize back to original image size
            original_width, original_height = original_sizes[0].item(), original_sizes[1].item()
            
            # Calculate zoom factors
            zoom_y = original_height / anomaly_map.shape[0]
            zoom_x = original_width / anomaly_map.shape[1]
            
            # Resize anomaly map to original size
            anomaly_map_resized = zoom(anomaly_map, (zoom_y, zoom_x), order=1)
            
            # Create output directory for this defect type
            defect_type = defect_types[0]
            img_name = img_names[0]
            save_dir = output_dir / defect_type
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Save as TIFF file
            save_path = save_dir / f"{img_name}.tiff"
            tiff.imwrite(str(save_path), anomaly_map_resized.astype(np.float32))
    
    print(f"Saved anomaly maps to: {output_dir}")


def main():
    """Generate anomaly maps for all categories"""
    
    # Configuration
    data_path = os.path.expanduser("~/mvtec_project/mvtec_anomaly_detection/")
    output_base_dir = "unet_vae_anomaly_maps"
    categories = ['bottle', 'cable', 'carpet']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Process each category
    for category in categories:
        print(f"\n{'='*60}")
        print(f"Processing category: {category.upper()}")
        print(f"{'='*60}")
        
        # Load trained model
        model = UNetVAE()
        model_path = f"{category}_final_model.pth"
        
        if not os.path.exists(model_path):
            print(f"ERROR: Model file {model_path} not found!")
            print("Please train the model first.")
            continue
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        
        # Generate anomaly maps
        generate_anomaly_maps(
            model=model,
            category=category,
            data_path=data_path,
            output_base_dir=output_base_dir,
            device=device
        )
    
    print(f"\n{'='*60}")
    print("DONE! Anomaly maps generated for all categories.")
    print(f"Output directory: {output_base_dir}/")
    print(f"{'='*60}")
    print("\nNext steps:")
    print("1. Run the MVTec evaluation script:")
    print(f"   python3.9 evaluate_experiment.py \\")
    print(f"       --dataset_base_dir {data_path} \\")
    print(f"       --anomaly_maps_dir {output_base_dir}/ \\")
    print(f"       --output_dir unet_vae_metrics/")
    print("\n2. View results:")
    print("   python3.9 print_metrics.py --metrics_folder unet_vae_metrics/")


if __name__ == "__main__":
    main()