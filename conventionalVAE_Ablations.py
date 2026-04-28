import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import json

# ==================== CONVENTIONAL VAE ====================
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
    
    return train_loader, test_loader


# ==================== TRAINING ====================
def train_model(model, train_loader, optimizer, device, beta):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for images, _ in train_loader:
        images = images.to(device)
        
        # Forward
        recon, mu, logvar = model(images)
        loss = loss_function(recon, images, mu, logvar, beta)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader.dataset)


# ==================== EVALUATION WITH AUROC ====================
def evaluate_model(model, test_loader, device):
    """
    Evaluate model and return AUROC.
    Uses reconstruction error as anomaly score.
    """
    model.eval()
    all_scores = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            recon, _, _ = model(images)
            
            # Compute reconstruction error for each image
            for i in range(images.size(0)):
                img = images[i:i+1]
                rec = recon[i:i+1]
                
                # Anomaly score = L1 reconstruction error
                score = F.l1_loss(rec, img, reduction='mean').item()
                
                all_scores.append(score)
                all_labels.append(labels[i].item())
    
    # Compute AUROC
    auroc = roc_auc_score(all_labels, all_scores)
    return auroc


# ==================== MAIN ABLATION STUDY ====================
if __name__ == "__main__":
    
    # Configuration
    data_path = os.path.expanduser("~/mvtec_project/mvtec_anomaly_detection/")
    categories = ['bottle', 'cable', 'carpet']
    batch_size = 8
    num_epochs = 10
    learning_rate = 1e-3
    
    # Ablation parameters
    latent_dims_to_test = [64, 128, 256, 512]
    beta_weights_to_test = [0.001, 0.01, 0.1, 1.0]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Store all results
    results = {}
    
    print("="*70)
    print("CONVENTIONAL VAE - ABLATION STUDY")
    print("="*70)
    
    # ==================== ABLATION 1: LATENT DIMENSIONS ====================
    print("\n" + "="*70)
    print("ABLATION STUDY 1: LATENT DIMENSION")
    print("(Beta fixed at 0.01)")
    print("="*70)
    
    for category in categories:
        print(f"\n{'='*70}")
        print(f"CATEGORY: {category.upper()}")
        print(f"{'='*70}")
        
        results[category] = {'latent_dim': {}, 'beta': {}}
        
        train_loader, test_loader = get_dataloaders(data_path, category, batch_size)
        
        print(f"Training images: {len(train_loader.dataset)}")
        print(f"Test images: {len(test_loader.dataset)}\n")
        
        for latent_dim in latent_dims_to_test:
            print(f"--- Testing Latent Dim: {latent_dim} ---")
            
            # Create model
            model = ConventionalVAE(latent_dim=latent_dim)
            model = model.to(device)
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            
            # Train
            for epoch in range(1, num_epochs + 1):
                avg_loss = train_model(model, train_loader, optimizer, device, beta=0.01)
                if epoch % 5 == 0:
                    print(f"  Epoch {epoch}/{num_epochs} - Loss: {avg_loss:.4f}")
            
            # Evaluate
            auroc = evaluate_model(model, test_loader, device)
            results[category]['latent_dim'][latent_dim] = auroc
            
            print(f"  AUROC: {auroc:.4f}")
            print()
    
    # ==================== ABLATION 2: BETA VALUES ====================
    print("\n" + "="*70)
    print("ABLATION STUDY 2: BETA (KL DIVERGENCE WEIGHT)")
    print("(Latent dim fixed at 256)")
    print("="*70)
    
    for category in categories:
        print(f"\n{'='*70}")
        print(f"CATEGORY: {category.upper()}")
        print(f"{'='*70}")
        
        train_loader, test_loader = get_dataloaders(data_path, category, batch_size)
        
        for beta in beta_weights_to_test:
            print(f"--- Testing Beta: {beta} ---")
            
            # Create model
            model = ConventionalVAE(latent_dim=256)
            model = model.to(device)
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            
            # Train
            for epoch in range(1, num_epochs + 1):
                avg_loss = train_model(model, train_loader, optimizer, device, beta=beta)
                if epoch % 5 == 0:
                    print(f"  Epoch {epoch}/{num_epochs} - Loss: {avg_loss:.4f}")
            
            # Evaluate
            auroc = evaluate_model(model, test_loader, device)
            results[category]['beta'][beta] = auroc
            
            print(f"  AUROC: {auroc:.4f}")
            print()
    
    # ==================== SUMMARY ====================
    print("\n" + "="*70)
    print("ABLATION STUDY - FINAL SUMMARY")
    print("="*70)
    
    for category in categories:
        print(f"\n{'='*50}")
        print(f"{category.upper()}")
        print(f"{'='*50}")
        
        print("\n1. LATENT DIMENSION RESULTS:")
        print(f"{'Latent Dim':<15} {'AUROC'}")
        print("-"*30)
        for dim, auroc in results[category]['latent_dim'].items():
            print(f"{dim:<15} {auroc:.4f}")
        
        best_dim = max(results[category]['latent_dim'], 
                      key=results[category]['latent_dim'].get)
        best_dim_auroc = results[category]['latent_dim'][best_dim]
        print(f"\n✓ Best: Latent Dim = {best_dim} (AUROC: {best_dim_auroc:.4f})")
        
        print("\n2. BETA WEIGHT RESULTS:")
        print(f"{'Beta':<15} {'AUROC'}")
        print("-"*30)
        for beta, auroc in results[category]['beta'].items():
            print(f"{beta:<15} {auroc:.4f}")
        
        best_beta = max(results[category]['beta'], 
                       key=results[category]['beta'].get)
        best_beta_auroc = results[category]['beta'][best_beta]
        print(f"\n✓ Best: Beta = {best_beta} (AUROC: {best_beta_auroc:.4f})")
    
    # Save results to JSON
    output_file = 'ablation_results.json'
    with open(output_file, 'w') as f:
        # Convert dict keys to strings for JSON serialization
        json_results = {}
        for cat in results:
            json_results[cat] = {
                'latent_dim': {str(k): v for k, v in results[cat]['latent_dim'].items()},
                'beta': {str(k): v for k, v in results[cat]['beta'].items()}
            }
        json.dump(json_results, f, indent=4)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}\n")