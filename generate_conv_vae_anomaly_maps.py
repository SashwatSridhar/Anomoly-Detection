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

# Import Conventional VAE class
class ConventionalVAE(nn.Module):
    """Conventional Convolutional VAE (NO skip connections)"""
    def __init__(self, latent_dim=256):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )
        
        # Latent space
        self.fc_mu = nn.Linear(256 * 16 * 16, latent_dim)
        self.fc_logvar = nn.Linear(256 * 16 * 16, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 256 * 16 * 16)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, 256, 16, 16)
        return self.decoder(h)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


class MVTecDataset(Dataset):
    """MVTec dataset that returns image paths for saving anomaly maps"""
    def __init__(self, root_dir, category, split='test', transform=None):
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        self.samples = []
        
        if split == 'test':
            test_dir = self.root_dir / category / 'test'
            for defect_folder in sorted(test_dir.iterdir()):
                if defect_folder.is_dir():
                    for img_path in sorted(defect_folder.glob('*.png')):
                        self.samples.append((
                            img_path,
                            defect_folder.name,
                            img_path.stem
                        ))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, defect_type, img_name = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        original_size = image.size
        
        if self.transform:
            image = self.transform(image)
        
        return image, defect_type, img_name, original_size


def generate_anomaly_maps(model, category, data_path, output_base_dir, device):
    """Generate pixel-level anomaly maps for MVTec evaluation"""
    model.eval()
    
    output_dir = Path(output_base_dir) / category / 'test'
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    test_dataset = MVTecDataset(
        root_dir=data_path,
        category=category,
        split='test',
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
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
            
            # Compute pixel-wise reconstruction error
            error = torch.abs(recon - images)
            
            # Average across RGB channels
            anomaly_map = error.mean(dim=1, keepdim=True)
            anomaly_map = anomaly_map.squeeze().cpu().numpy()
            
            # Resize to original size
            original_width, original_height = original_sizes[0].item(), original_sizes[1].item()
            zoom_y = original_height / anomaly_map.shape[0]
            zoom_x = original_width / anomaly_map.shape[1]
            anomaly_map_resized = zoom(anomaly_map, (zoom_y, zoom_x), order=1)
            
            # Save
            defect_type = defect_types[0]
            img_name = img_names[0]
            save_dir = output_dir / defect_type
            save_dir.mkdir(parents=True, exist_ok=True)
            
            save_path = save_dir / f"{img_name}.tiff"
            tiff.imwrite(str(save_path), anomaly_map_resized.astype(np.float32))
    
    print(f"Saved anomaly maps to: {output_dir}")


def main():
    """Generate anomaly maps for all categories"""
    
    data_path = os.path.expanduser("~/mvtec_project/mvtec_anomaly_detection/")
    output_base_dir = "conv_vae_anomaly_maps"
    categories = ['bottle', 'cable', 'carpet']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    for category in categories:
        print(f"\n{'='*60}")
        print(f"Processing category: {category.upper()}")
        print(f"{'='*60}")
        
        model = ConventionalVAE(latent_dim=256)
        model_path = f"conv_vae_{category}_final.pth"
        
        if not os.path.exists(model_path):
            print(f"ERROR: Model file {model_path} not found!")
            continue
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        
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
    print(f"       --output_dir conv_vae_metrics/ \\")
    print(f"       --evaluated_objects bottle cable carpet")
    print("\n2. View results:")
    print("   python3.9 print_metrics.py --metrics_folder conv_vae_metrics/")


if __name__ == "__main__":
    main()