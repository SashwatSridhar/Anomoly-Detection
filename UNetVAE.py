import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from pathlib import Path

class UNetVAE(nn.Module):
    """
    U-Net style Variational Autoencoder for anomaly detection.
    
    How it works:
    1. ENCODER: Compresses image down to a small latent code 'z'
    2. LATENT SPACE: The compressed representation (256 numbers that represent the image)
    3. DECODER: Reconstructs image from latent code
    4. SKIP CONNECTIONS: Copy features from encoder to decoder to preserve details
    
    For anomaly detection:
    - Train ONLY on defect free images
    - Model learns to reconstruct normal images well
    - When given a defective image, reconstruction will be poor (high error)
    - High reconstruction error = ANOMALY DETECTED!
    """
    
    def __init__(self):
        super().__init__()
        
        # ENCODER (Compress Image) 
        # Each encoder block has 2 convolutional layers
        # Conv2d(in_channels, out_channels, kernel_size, padding)
        
        # Encoder Block 1: RGB (3 channels) -> 32 feature maps
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 3 RGB channels -> 32 features
            nn.ReLU(), # Activation function (adds non-linearity)
            nn.Conv2d(32, 32, kernel_size=3, padding=1),  # Keep 32 features
            nn.ReLU()
        )
        
        # Encoder Block 2: 32 -> 64 feature maps
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # Encoder Block 3: 64 -> 128 feature maps
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # Max Pooling: Reduces image size by half (downsampling)
        # Example: 256x256 -> 128x128 -> 64x64 -> 32x32
        self.pool = nn.MaxPool2d(2)  # Takes max value from each 2x2 region
        
        # LATENT SPACE (VAE) 
        # After 3 pooling operations: 256x256 -> 128x128 -> 64x64 -> 32x32
        # Feature map size: [batch_size, 128 channels, 32 height, 32 width]
        # Total features: 128 * 32 * 32 = 131,072 numbers
        
        # We compress these 131,072 numbers down to just 256 numbers!
        # This is the "latent code" z - a compact representation of the image
        
        # For VAE, we learn TWO things about z:
        # 1. mu (mean): The average value of z
        # 2. logvar (log variance): How much z can vary
        self.fc_mu = nn.Linear(128 * 32 * 32, 256)  # Learn mean of z
        self.fc_logvar = nn.Linear(128 * 32 * 32, 256)  # Learn variance of z
        
        # Decoder needs to expand z back to feature maps
        self.fc_decode = nn.Linear(256, 128 * 32 * 32)  # 256 -> 131,072
        
        # DECODER (Reconstruct Image) 
        # ConvTranspose2d = "Upsampling convolution" - makes image bigger
        # stride=2 doubles the size: 32x32 -> 64x64 -> 128x128 -> 256x256

        # Decoder Block 1: Upsample from 32x32 -> 64x64
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2),  # Keep 128 channels
            nn.ReLU()
        )

        # After skip with e3: 128 + 128 = 256 channels
        # So dec2 input should be 256, not 128!
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2),  # 256 -> 64
            nn.ReLU()
        )

        # After skip with e2: 64 + 64 = 128 channels
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2),  # 128 -> 32
            nn.ReLU()
        )

        # After skip with e1: 32 + 32 = 64 channels
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(64, 3, kernel_size=3, padding=1),  # 64 -> 3 (RGB)
            nn.Sigmoid()
        )
    
    def encode_to_latent(self, x):
        """
        Convert feature maps to latent code z.
        
        Input: x is [batch, 128, 32, 32] = 3D feature maps
        Output: mu and logvar, each [batch, 256] = 1D vectors
        
        This is where we compress the image representation!
        """
        # Flatten 3D feature maps into 1D vector
        # [batch, 128, 32, 32] -> [batch, 131072]
        x = x.view(x.size(0), -1)  # -1 means "calculate this dimension automatically"
        
        # Calculate mean and log-variance of latent code
        mu = self.fc_mu(x)  # [batch, 256]
        logvar = self.fc_logvar(x)  # [batch, 256]
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """
        The "reparameterization trick" - core of VAE!
        
        Instead of sampling z directly (which breaks backpropagation),
        we use: z = mu + sigma * epsilon
        where epsilon is random noise from standard normal distribution
        
        This allows gradients to flow through the sampling process.
        
        Input: mu [batch, 256], logvar [batch, 256]
        Output: z [batch, 256] - the actual latent code
        """
        # Convert log-variance to standard deviation
        # logvar = log(sigma^2), so sigma = exp(0.5 * logvar)
        std = torch.exp(0.5 * logvar)
        
        # Sample random noise with same shape as std
        # This is epsilon ~ N(0, 1)
        eps = torch.randn_like(std)
        
        # z = mu + sigma * epsilon
        return mu + eps * std
    
    def forward(self, x):
        """
        Forward pass through the entire U-Net VAE.
        
        Input: x is image [batch, 3, 256, 256]
        Output: 
            - reconstructed image [batch, 3, 256, 256]
            - mu [batch, 256]
            - logvar [batch, 256]
        
        The mu and logvar are needed for calculating KL divergence loss.
        """
        
        # ==================== ENCODER PATH (Going Down) ====================
        # We SAVE encoder outputs (e1, e2, e3) for skip connections later!
        
        e1 = self.enc1(x)              # [batch, 32, 256, 256] - First encoding
        p1 = self.pool(e1)             # [batch, 32, 128, 128] - Pool (shrink)
        
        e2 = self.enc2(p1)             # [batch, 64, 128, 128] - Second encoding
        p2 = self.pool(e2)             # [batch, 64, 64, 64]   - Pool (shrink)
        
        e3 = self.enc3(p2)             # [batch, 128, 64, 64]  - Third encoding
        p3 = self.pool(e3)             # [batch, 128, 32, 32]  - Pool (shrink)
        
        # ==================== LATENT SPACE (Bottleneck) ====================
        # Compress to 256-dimensional latent code
        mu, logvar = self.encode_to_latent(p3)  # Both [batch, 256]
        
        # Sample latent code z using reparameterization trick
        z = self.reparameterize(mu, logvar)  # [batch, 256]
        
        # Expand z back to feature map size for decoder
        z_decoded = self.fc_decode(z)  # [batch, 131072]
        z_decoded = z_decoded.view(-1, 128, 32, 32)  # Reshape to [batch, 128, 32, 32]
        
        # ==================== DECODER PATH (Going Up) ====================

        # Decoder layer 1: Upsample 32x32 -> 64x64
        d1 = self.dec1(z_decoded)       # [batch, 128, 64, 64]
        d1 = torch.cat([d1, e3], dim=1) # [batch, 256, 64, 64] - 128+128=256!

        # Decoder layer 2: Upsample 64x64 -> 128x128
        d2 = self.dec2(d1)              # [batch, 64, 128, 128]
        d2 = torch.cat([d2, e2], dim=1) # [batch, 128, 128, 128] - 64+64=128!

        # Decoder layer 3: Upsample 128x128 -> 256x256
        d3 = self.dec3(d2)              # [batch, 32, 256, 256]
        d3 = torch.cat([d3, e1], dim=1) # [batch, 64, 256, 256] - 32+32=64!

        # Final layer: 256x256 -> 256x256 (just reduce channels to RGB)
        d4 = self.dec4(d3)              # [batch, 3, 256, 256]

        return d4, mu, logvar


# ==================== LOSS FUNCTION ====================
def loss_function(recon_x, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss + KL Divergence Loss
    
    1. Reconstruction Loss (MSE): How well did we reconstruct the image?
       - Measures pixel-wise difference between input and output
       - Lower = better reconstruction
    
    2. KL Divergence Loss: How close is our latent distribution to standard normal?
       - Forces latent space to be well-organized and continuous
       - Prevents overfitting and enables sampling
    
    For anomaly detection:
    - Normal images: Low reconstruction loss (model learned them well)
    - Defective images: HIGH reconstruction loss (model never saw these!)
    
    Args:
        recon_x: Reconstructed image [batch, 3, 256, 256]
        x: Original image [batch, 3, 256, 256]
        mu: Mean of latent distribution [batch, 256]
        logvar: Log-variance of latent distribution [batch, 256]
    
    Returns:
        Total loss (scalar) = MSE + KL
    """
    
    # Reconstruction loss: Mean Squared Error between pixels
    # reduction='sum' adds up all pixel differences
    MSE = F.mse_loss(recon_x, x, reduction='sum')
    
    # KL Divergence loss: How far is our distribution from N(0,1)?
    # Formula: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    # This comes from the math of VAE (see Kingma & Welling 2014 paper)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Total loss
    # You can add a weight to KLD (beta-VAE): return MSE + beta * KLD
    # For now, use beta=1 (standard VAE)
    return MSE + 0.01 * KLD  # Much smaller beta = focus on reconstruction


# ==================== DATASET CLASS ====================
class MVTecDataset(Dataset):
    """
    Custom dataset for MVTec anomaly detection.
    
    For TRAINING: Load only 'good' (normal) images from train folder
    For TESTING: Load all images from test folder (good + defects)
    """
    def __init__(self, root_dir, category, split='train', transform=None):
        """
        Args:
            root_dir: Path to mvtec_anomaly_detection folder
            category: Product category (e.g., 'bottle', 'cable', 'carpet')
            split: 'train' or 'test'
            transform: Image transformations
        """
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []  # 0 = good, 1 = defect
        
        # Build image list
        if split == 'train':
            # Training: Only use 'good' folder
            good_dir = self.root_dir / category / 'train' / 'good'
            for img_path in good_dir.glob('*.png'):
                self.images.append(img_path)
                self.labels.append(0)  # All training images are good
        
        elif split == 'test':
            # Testing: Use all subfolders in test (good + defect types)
            test_dir = self.root_dir / category / 'test'
            for defect_folder in test_dir.iterdir():
                if defect_folder.is_dir():
                    for img_path in defect_folder.glob('*.png'):
                        self.images.append(img_path)
                        # Label: 0 if 'good', 1 if any defect type
                        label = 0 if defect_folder.name == 'good' else 1
                        self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label


# ==================== DATA LOADING ====================
def get_dataloaders(data_path, category='bottle', batch_size=8):
    """
    Create train and test dataloaders for a specific MVTec category.
    
    Args:
        data_path: Path to mvtec_anomaly_detection folder
        category: Which product to train on (e.g., 'bottle', 'cable')
        batch_size: Number of images per batch
    
    Returns:
        train_loader, test_loader
    """
    
    # Define transformations
    transform = transforms.Compose([
        transforms.Resize((256, 256)),  # Resize to 256x256
        transforms.ToTensor(),           # Convert to tensor [0, 1]
    ])
    
    # Create datasets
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
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,   # Shuffle training data
        num_workers=2   # Parallel data loading
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle test data
        num_workers=2
    )
    
    print(f"Category: {category}")
    print(f"Training images (all good): {len(train_dataset)}")
    print(f"Test images (good + defects): {len(test_dataset)}")
    
    return train_loader, test_loader


# ==================== TRAINING FUNCTION ====================
def train_model(model, train_loader, optimizer, device, epoch):
    """
    Train the model for one epoch.
    
    Returns:
        Average loss for this epoch
    """
    model.train()  # Set to training mode
    total_loss = 0
    
    for batch_idx, (images, _) in enumerate(train_loader):
        # Move to GPU
        images = images.to(device)
        
        # Forward pass
        recon_images, mu, logvar = model(images)
        
        # Calculate loss
        loss = loss_function(recon_images, images, mu, logvar)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Accumulate loss
        total_loss += loss.item()
        
        # Print progress every 10 batches
        if batch_idx % 10 == 0:
            print(f'Epoch {epoch} [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}')
    
    # Return average loss
    avg_loss = total_loss / len(train_loader.dataset)
    return avg_loss


# ==================== TESTING FUNCTION ====================
def test_model(model, test_loader, device):
    """
    Test the model and calculate anomaly scores.
    
    Returns:
        List of (anomaly_score, true_label) for each test image
    """
    model.eval()  # Set to evaluation mode
    results = []
    
    with torch.no_grad():  # No gradients needed for testing
        for images, labels in test_loader:
            images = images.to(device)
            
            # Forward pass
            recon_images, mu, logvar = model(images)
            
            # Calculate anomaly score for each image in batch
            for i in range(images.size(0)):
                img = images[i:i+1]  # Single image
                recon = recon_images[i:i+1]
                
                # Anomaly score = reconstruction error
                anomaly_score = F.l1_loss(recon, img, reduction='mean').item()
                true_label = labels[i].item()  # 0=good, 1=defect
                
                results.append((anomaly_score, true_label))
    
    return results

# Add after test_model function
def test_model_latent_distance(model, test_loader, train_loader, device):
    """
    Test using latent space distance for anomaly detection.
    
    Strategy:
    1. Compute latent codes (mu) for all training images
    2. Calculate mean latent vector of training set
    3. For test images, measure distance from this mean
    4. Large distance = anomaly
    
    Returns:
        List of (anomaly_score, true_label) for each test image
    """
    model.eval()
    
    # Step 1: Collect latent codes from training set (normal images only)
    print("Computing training set latent distribution...")
    train_latents = []
    
    with torch.no_grad():
        for images, _ in train_loader:
            images = images.to(device)
            _, mu, _ = model(images)  # Get latent mean
            train_latents.append(mu)
    
    # Concatenate all training latents
    train_latents = torch.cat(train_latents, dim=0)  # [num_train_images, latent_dim]
    
    # Calculate mean latent vector (center of "normal" distribution)
    latent_mean = train_latents.mean(dim=0)  # [latent_dim]
    
    print(f"Training latent mean shape: {latent_mean.shape}")
    print(f"Number of training samples: {train_latents.shape[0]}")
    
    # Step 2: Test images - measure distance from latent mean
    results = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            _, mu, _ = model(images)  # Get latent mean for test image
            
            # Calculate distance from training mean for each image
            for i in range(images.size(0)):
                test_mu = mu[i]  # [latent_dim]
                
                # Euclidean distance in latent space
                distance = torch.norm(test_mu - latent_mean).item()
                
                true_label = labels[i].item()
                results.append((distance, true_label))
    
    return results

def save_reconstruction_samples(model, test_loader, device, num_samples=5):
    """Save some example reconstructions to see what's happening"""
    from torchvision.utils import save_image
    import os
    
    model.eval()
    os.makedirs('reconstructions', exist_ok=True)
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(test_loader):
            if i >= num_samples:
                break
            
            images = images.to(device)
            recon, _, _ = model(images)
            
            # Save original and reconstruction side by side
            comparison = torch.cat([images[:4], recon[:4]])
            save_image(comparison.cpu(), 
                      f'reconstructions/batch_{i}.png', 
                      nrow=4)
    
    print("Saved reconstruction samples to 'reconstructions/' folder")


if __name__ == "__main__":
    
    # ==================== HYPERPARAMETERS ====================
    data_path = os.path.expanduser("~/mvtec_project/mvtec_anomaly_detection/")
    categories_to_test = ['bottle', 'cable', 'carpet']  # Test multiple categories
    batch_size = 8       # Adjust based on GPU memory
    num_epochs = 10      # Number of training epochs
    learning_rate = 1e-3
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Store results across categories
    all_results = {}
    
    # ==================== LOOP THROUGH CATEGORIES ====================
    for category in categories_to_test:
        print(f"\n{'='*70}")
        print(f"TESTING CATEGORY: {category.upper()}")
        print(f"{'='*70}\n")
        
        # ==================== LOAD DATA ====================
        train_loader, test_loader = get_dataloaders(
            data_path=data_path,
            category=category,
            batch_size=batch_size
        )
        
        # ==================== CREATE MODEL ====================
        model = UNetVAE()
        model = model.to(device)
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {num_params:,}")
        
        # ==================== CREATE OPTIMIZER ====================
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # ==================== TRAINING LOOP ====================
        print("\n=== Starting Training ===")
        for epoch in range(1, num_epochs + 1):
            avg_loss = train_model(model, train_loader, optimizer, device, epoch)
            print(f"Epoch {epoch}/{num_epochs} - Average Loss: {avg_loss:.4f}\n")
            
            # Save model every 5 epochs
            if epoch % 5 == 0:
                save_path = f"{category}_model_epoch_{epoch}.pth"
                torch.save(model.state_dict(), save_path)
                print(f"Model saved to {save_path}")
        
        # ==================== TESTING (RECONSTRUCTION ERROR) ====================
        print("\n=== Testing with Reconstruction Error ===")
        results_recon = test_model(model, test_loader, device)
        
        # Separate scores by label
        good_scores = [score for score, label in results_recon if label == 0]
        defect_scores = [score for score, label in results_recon if label == 1]
        
        print(f"\nGood images: {len(good_scores)}")
        print(f"  Average anomaly score: {sum(good_scores)/len(good_scores):.6f}")
        print(f"\nDefective images: {len(defect_scores)}")
        print(f"  Average anomaly score: {sum(defect_scores)/len(defect_scores):.6f}")
        
        if defect_scores:
            threshold = (sum(good_scores)/len(good_scores) + sum(defect_scores)/len(defect_scores)) / 2
            print(f"\nSuggested threshold: {threshold:.6f}")
            
            correct = sum(1 for score, label in results_recon 
                         if (score > threshold and label == 1) or (score <= threshold and label == 0))
            accuracy_recon = correct / len(results_recon) * 100
            print(f"Detection accuracy (Reconstruction): {accuracy_recon:.2f}%")
        else:
            accuracy_recon = 0.0
        
        # ==================== TESTING (LATENT SPACE DISTANCE) ====================
        print("\n=== Testing with Latent Space Distance ===")
        results_latent = test_model_latent_distance(model, test_loader, train_loader, device)
        
        # Separate scores by label
        good_scores_latent = [score for score, label in results_latent if label == 0]
        defect_scores_latent = [score for score, label in results_latent if label == 1]
        
        print(f"\nGood images: {len(good_scores_latent)}")
        print(f"  Average distance: {sum(good_scores_latent)/len(good_scores_latent):.6f}")
        print(f"\nDefective images: {len(defect_scores_latent)}")
        print(f"  Average distance: {sum(defect_scores_latent)/len(defect_scores_latent):.6f}")
        
        if defect_scores_latent:
            threshold_latent = (sum(good_scores_latent)/len(good_scores_latent) + sum(defect_scores_latent)/len(defect_scores_latent)) / 2
            print(f"\nSuggested threshold: {threshold_latent:.6f}")
            
            correct_latent = sum(1 for score, label in results_latent 
                                if (score > threshold_latent and label == 1) or (score <= threshold_latent and label == 0))
            accuracy_latent = correct_latent / len(results_latent) * 100
            print(f"Detection accuracy (Latent Distance): {accuracy_latent:.2f}%")
        else:
            accuracy_latent = 0.0
        
        # ==================== COMPARISON ====================
        print("\n" + "="*50)
        print("COMPARISON OF METHODS")
        print("="*50)
        print(f"Reconstruction Error Method: {accuracy_recon:.2f}%")
        print(f"Latent Space Distance Method: {accuracy_latent:.2f}%")
        if accuracy_latent > accuracy_recon:
            improvement = accuracy_latent - accuracy_recon
            print(f"✓ Latent distance is BETTER by {improvement:.2f}%")
        else:
            improvement = accuracy_recon - accuracy_latent
            print(f"✓ Reconstruction is BETTER by {improvement:.2f}%")
        print("="*50)
        
        # Save reconstruction samples
        save_reconstruction_samples(model, test_loader, device)
        
        # Save final model
        torch.save(model.state_dict(), f"{category}_final_model.pth")
        print(f"\nFinal model saved to {category}_final_model.pth")
        
        # Store results
        all_results[category] = {
            'recon_accuracy': accuracy_recon,
            'latent_accuracy': accuracy_latent,
            'best_method': 'Latent' if accuracy_latent > accuracy_recon else 'Reconstruction'
        }
    
    # ==================== FINAL SUMMARY ====================
    print("\n" + "="*70)
    print("FINAL SUMMARY ACROSS ALL CATEGORIES")
    print("="*70)
    print(f"{'Category':<15} {'Reconstruction':<18} {'Latent Distance':<18} {'Best Method'}")
    print("-"*70)
    
    total_recon = 0
    total_latent = 0
    
    for cat, results in all_results.items():
        print(f"{cat:<15} {results['recon_accuracy']:>6.2f}%          {results['latent_accuracy']:>6.2f}%             {results['best_method']}")
        total_recon += results['recon_accuracy']
        total_latent += results['latent_accuracy']
    
    print("-"*70)
    avg_recon = total_recon / len(all_results)
    avg_latent = total_latent / len(all_results)
    print(f"{'AVERAGE':<15} {avg_recon:>6.2f}%          {avg_latent:>6.2f}%")
    print("="*70)
    
    print(f"\nOverall Best Method: {'Latent Distance' if avg_latent > avg_recon else 'Reconstruction Error'}")
    print(f"Average Accuracy Across All Categories: {max(avg_recon, avg_latent):.2f}%")

"""
QUESTIONS SECTION
- Why learn mu and logvar? → VAE learns fuzzy patterns, not exact memorization
- Why 128→64 not 64→128? → Spatial size DOUBLES (upsampling), channels REDUCE (simplification)
- Why is input 128 channels? → Skip connections add channels: 64 + 64 = 128
- Why Sigmoid? → Forces output to be valid pixel values (0-1)
- Are 0-1 values just black/white? → No! RGB has 3 channels, EACH is 0-1
- Is x 3D? → Actually 4D: [batch, channels, height, width]
- What is log variance? → Measures "how fuzzy/different" the representation can be
- What does randn_like do? → Makes random numbers with the same shape
- Where does F come from? → Import at top of file (torch.nn.functional as F)
- Why d3→e1, d2→e2, d1→e3? → Matching spatial sizes for skip connections
- Where is reconstruction error calculated? → In test_model() using F.l1_loss(recon, img)
- How do 3 channels become 32 features? → 32 learned filters scan RGB input, each detecting different patterns
- What does kernel_size=3 mean? → 3×3 sliding window that scans across image
- How is it 128 channels? → enc3 outputs 128 feature maps, each 32×32 pixels = 131,072 total numbers
- What are nn.Linear parameters? → Linear(131072, 256) compresses 131k features → 256 latent code
- Why kernel_size=2 in decoder? → kernel=2 + stride=2 exactly doubles spatial size (32×32 → 64×64)
- How do skip connections work? → Concatenate decoder output with matching encoder layer along channel dimension (e.g., 128+128=256)
- What does x.view() do? → Reshapes/flattens tensor: [batch,128,32,32] → [batch,131072]
- What is x.size(0)? → Batch size (number of images in batch)
- What are gradients? → Measure how changing parameters affects loss; needed for learning via backpropagation
- Why reparameterization trick? → z = mu + sigma*epsilon allows gradients to flow through sampling (direct sampling blocks backprop)
- Why convert log-variance to std? → We store log(σ²) for numerical stability; σ = exp(0.5*logvar)
- Are pool and stride opposites? → YES! MaxPool2d shrinks (downsampling), ConvTranspose2d with stride=2 grows (upsampling)
- What does dim=0 mean in torch.cat? → Concatenate along batch dimension (stack batches vertically into one tensor)
- Why is ground_truth/ folder ignored? → Contains pixel-level masks for evaluation; not needed for basic training
- What is the accuracy measuring? → Anomaly detection accuracy: % of images correctly classified as good vs defective
"""