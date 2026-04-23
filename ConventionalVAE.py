import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from pathlib import Path

class ConventionalVAE(nn.Module):
    """
    Conventional Convolutional VAE (NO skip connections).
    
    Simpler architecture than U-Net VAE:
    - Encoder: Convolutional layers that compress image
    - Latent space: Small bottleneck (256 dimensions)
    - Decoder: Transposed convolutions that reconstruct
    - NO skip connections between encoder and decoder
    
    For anomaly detection:
    - Train ONLY on normal images
    - Defects should have higher reconstruction error
    """
    
    def __init__(self, latent_dim=256):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # ==================== ENCODER ====================
        # Compress 256x256x3 -> smaller feature maps
        
        self.encoder = nn.Sequential(
            # Layer 1: 256x256x3 -> 128x128x32
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            
            # Layer 2: 128x128x32 -> 64x64x64
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            
            # Layer 3: 64x64x64 -> 32x32x128
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            
            # Layer 4: 32x32x128 -> 16x16x256
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )
        
        # Latent space: 16x16x256 = 65,536 -> 256
        self.fc_mu = nn.Linear(256 * 16 * 16, latent_dim)
        self.fc_logvar = nn.Linear(256 * 16 * 16, latent_dim)
        
        # Decode latent back to feature maps
        self.fc_decode = nn.Linear(latent_dim, 256 * 16 * 16)
        
        # ==================== DECODER ====================
        # Reconstruct from feature maps back to image
        # NO skip connections!
        
        self.decoder = nn.Sequential(
            # Layer 1: 16x16x256 -> 32x32x128
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            
            # Layer 2: 32x32x128 -> 64x64x64
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            
            # Layer 3: 64x64x64 -> 128x128x32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            
            # Layer 4: 128x128x32 -> 256x256x3
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def encode(self, x):
        """Encode image to latent distribution parameters"""
        # Pass through encoder
        h = self.encoder(x)  # [batch, 256, 16, 16]
        
        # Flatten
        h = h.view(h.size(0), -1)  # [batch, 65536]
        
        # Get mu and logvar
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent code to image"""
        # Expand to feature maps
        h = self.fc_decode(z)  # [batch, 65536]
        h = h.view(-1, 256, 16, 16)  # [batch, 256, 16, 16]
        
        # Pass through decoder
        return self.decoder(h)  # [batch, 3, 256, 256]
    
    def forward(self, x):
        """Full forward pass"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


# ==================== LOSS FUNCTION ====================
def loss_function(recon_x, x, mu, logvar, beta=0.01):
    """VAE loss with adjustable beta"""
    MSE = F.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + beta * KLD


# ==================== DATASET CLASS ====================
class MVTecDataset(Dataset):
    """MVTec Anomaly Detection Dataset"""
    def __init__(self, root_dir, category, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []
        
        if split == 'train':
            good_dir = self.root_dir / category / 'train' / 'good'
            for img_path in good_dir.glob('*.png'):
                self.images.append(img_path)
                self.labels.append(0)
        
        elif split == 'test':
            test_dir = self.root_dir / category / 'test'
            for defect_folder in test_dir.iterdir():
                if defect_folder.is_dir():
                    for img_path in defect_folder.glob('*.png'):
                        self.images.append(img_path)
                        label = 0 if defect_folder.name == 'good' else 1
                        self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


# ==================== DATA LOADING ====================
def get_dataloaders(data_path, category='bottle', batch_size=8):
    """Create train and test dataloaders"""
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    train_dataset = MVTecDataset(
        root_dir=data_path,
        category=category,
        split='train',
        transform=transform
    )
    
    test_dataset = MVTecDataset(
        root_dir=data_path,
        category=category,
        split='test',
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    print(f"Category: {category}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Test images: {len(test_dataset)}")
    
    return train_loader, test_loader


# ==================== TRAINING ====================
def train_model(model, train_loader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for batch_idx, (images, _) in enumerate(train_loader):
        images = images.to(device)
        
        # Forward
        recon, mu, logvar = model(images)
        loss = loss_function(recon, images, mu, logvar)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % 10 == 0:
            print(f'Epoch {epoch} [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}')
    
    return total_loss / len(train_loader.dataset)


# ==================== TESTING ====================
def test_model(model, test_loader, device):
    """Test with reconstruction error"""
    model.eval()
    results = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            recon, _, _ = model(images)
            
            for i in range(images.size(0)):
                img = images[i:i+1]
                rec = recon[i:i+1]
                
                # Anomaly score = L1 reconstruction error
                score = F.l1_loss(rec, img, reduction='mean').item()
                label = labels[i].item()
                
                results.append((score, label))
    
    return results


def test_model_latent_distance(model, test_loader, train_loader, device):
    """Test with latent space distance"""
    model.eval()
    
    # Get training latent distribution
    print("Computing training latent distribution...")
    train_latents = []
    
    with torch.no_grad():
        for images, _ in train_loader:
            images = images.to(device)
            mu, _ = model.encode(images)
            train_latents.append(mu)
    
    train_latents = torch.cat(train_latents, dim=0)
    latent_mean = train_latents.mean(dim=0)
    
    print(f"Training samples: {train_latents.shape[0]}")
    
    # Test
    results = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            mu, _ = model.encode(images)
            
            for i in range(images.size(0)):
                distance = torch.norm(mu[i] - latent_mean).item()
                label = labels[i].item()
                results.append((distance, label))
    
    return results


def save_reconstructions(model, test_loader, device, category, num_samples=5):
    """Save reconstruction examples"""
    from torchvision.utils import save_image
    
    model.eval()
    os.makedirs(f'conv_vae_reconstructions', exist_ok=True)
    
    with torch.no_grad():
        for i, (images, _) in enumerate(test_loader):
            if i >= num_samples:
                break
            
            images = images.to(device)
            recon, _, _ = model(images)
            
            comparison = torch.cat([images[:4], recon[:4]])
            save_image(comparison.cpu(), 
                      f'conv_vae_reconstructions/{category}_batch_{i}.png', 
                      nrow=4)
    
    print(f"Saved reconstructions to 'conv_vae_reconstructions/' folder")


# ==================== MAIN ====================
if __name__ == "__main__":
    
    # Hyperparameters
    data_path = os.path.expanduser("~/mvtec_project/mvtec_anomaly_detection/")
    categories = ['bottle', 'cable', 'carpet']
    batch_size = 8
    num_epochs = 10
    learning_rate = 1e-3
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    all_results = {}
    
    # Test each category
    for category in categories:
        print(f"\n{'='*70}")
        print(f"CONVENTIONAL VAE - CATEGORY: {category.upper()}")
        print(f"{'='*70}\n")
        
        # Load data
        train_loader, test_loader = get_dataloaders(data_path, category, batch_size)
        
        # Create model
        model = ConventionalVAE(latent_dim=256)
        model = model.to(device)
        
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {num_params:,}\n")
        
        # Optimizer
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Train
        print("=== Training ===")
        for epoch in range(1, num_epochs + 1):
            avg_loss = train_model(model, train_loader, optimizer, device, epoch)
            print(f"Epoch {epoch}/{num_epochs} - Avg Loss: {avg_loss:.4f}\n")
            
            if epoch % 5 == 0:
                torch.save(model.state_dict(), f"conv_vae_{category}_epoch_{epoch}.pth")
        
        # Test - Reconstruction Error
        print("\n=== Testing: Reconstruction Error ===")
        results_recon = test_model(model, test_loader, device)
        
        good = [s for s, l in results_recon if l == 0]
        defect = [s for s, l in results_recon if l == 1]
        
        print(f"Good:   {len(good):3d} images, avg score: {sum(good)/len(good):.6f}")
        print(f"Defect: {len(defect):3d} images, avg score: {sum(defect)/len(defect):.6f}")
        
        threshold = (sum(good)/len(good) + sum(defect)/len(defect)) / 2
        correct = sum(1 for s, l in results_recon 
                     if (s > threshold and l == 1) or (s <= threshold and l == 0))
        acc_recon = correct / len(results_recon) * 100
        print(f"Accuracy: {acc_recon:.2f}%")
        
        # Test - Latent Distance
        print("\n=== Testing: Latent Distance ===")
        results_latent = test_model_latent_distance(model, test_loader, train_loader, device)
        
        good_l = [s for s, l in results_latent if l == 0]
        defect_l = [s for s, l in results_latent if l == 1]
        
        print(f"Good:   {len(good_l):3d} images, avg distance: {sum(good_l)/len(good_l):.6f}")
        print(f"Defect: {len(defect_l):3d} images, avg distance: {sum(defect_l)/len(defect_l):.6f}")
        
        threshold_l = (sum(good_l)/len(good_l) + sum(defect_l)/len(defect_l)) / 2
        correct_l = sum(1 for s, l in results_latent 
                       if (s > threshold_l and l == 1) or (s <= threshold_l and l == 0))
        acc_latent = correct_l / len(results_latent) * 100
        print(f"Accuracy: {acc_latent:.2f}%")
        
        # Save reconstructions
        save_reconstructions(model, test_loader, device, category)
        
        # Save model
        torch.save(model.state_dict(), f"conv_vae_{category}_final.pth")
        
        # Store results
        all_results[category] = {
            'recon': acc_recon,
            'latent': acc_latent
        }
    
    # Final summary
    print(f"\n{'='*70}")
    print("CONVENTIONAL VAE - FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"{'Category':<15} {'Reconstruction':<18} {'Latent Distance'}")
    print("-"*70)
    
    total_recon = 0
    total_latent = 0
    
    for cat, res in all_results.items():
        print(f"{cat:<15} {res['recon']:>6.2f}%          {res['latent']:>6.2f}%")
        total_recon += res['recon']
        total_latent += res['latent']
    
    print("-"*70)
    print(f"{'AVERAGE':<15} {total_recon/len(all_results):>6.2f}%          {total_latent/len(all_results):>6.2f}%")
    print(f"{'='*70}\n")