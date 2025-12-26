import modal

app = modal.App("perceiver-cifar10")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch",
    "torchvision",
    "einops>=0.3",
    "pytorch-optimizer",
    "wandb",
).env({
    "WANDB_PROJECT": "perceiver-cifar10",
    "WANDB_API_KEY": "5c0d2d6b1fcad21af4e0cc3894c119285c4ddae5"
}).add_local_python_source("perceiver_pytorch")

@app.function(gpu="t4", image=image, timeout=3600)
def train():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import wandb
    
    from perceiver_pytorch.perceiver_pytorch import Perceiver
    
    # Centralized hyperparameters
    config = {
        # Training
        "batch_size": 32,
        "learning_rate": 1e-3,
        "num_epochs": 5,
        "num_workers": 2,
        "log_interval": 100,
        
        # Model architecture
        "num_freq_bands": 6,
        "depth": 4,
        "max_freq": 10.0,
        "input_channels": 3,
        "input_axis": 2,
        "num_latents": 256,
        "latent_dim": 512,
        "cross_heads": 1,
        "latent_heads": 8,
        "cross_dim_head": 64,
        "latent_dim_head": 64,
        "num_classes": 10,
        "attn_dropout": 0.1,
        "ff_dropout": 0.1,
        "weight_tie_layers": False,
        "fourier_encode_data": True,
        "self_per_cross_attn": 1,
        "final_classifier_head": True,
        
        # Data
        "data_root": "./data",
        "normalize_mean": (0.4914, 0.4822, 0.4465),
        "normalize_std": (0.2023, 0.1994, 0.2010),
        
        # Optimizer
        "optimizer": "Lamb",
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    wandb.init(
        project="perceiver-cifar10",
        config=config
    )

    # Add RandAugment to the transform pipeline
    from torchvision.transforms import RandAugment

    transform = transforms.Compose([
        RandAugment(),
        transforms.ToTensor(),
        transforms.Normalize(config["normalize_mean"], config["normalize_std"])
    ])

    
    train_dataset = datasets.CIFAR10(
        root=config["data_root"],
        train=True,
        download=True,
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"]
    )
    
    test_dataset = datasets.CIFAR10(
        root=config["data_root"],
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"]
    )
    
    model = Perceiver(
        num_freq_bands=config["num_freq_bands"],
        depth=config["depth"],
        max_freq=config["max_freq"],
        input_channels=config["input_channels"],
        input_axis=config["input_axis"],
        num_latents=config["num_latents"],
        latent_dim=config["latent_dim"],
        cross_heads=config["cross_heads"],
        latent_heads=config["latent_heads"],
        cross_dim_head=config["cross_dim_head"],
        latent_dim_head=config["latent_dim_head"],
        num_classes=config["num_classes"],
        attn_dropout=config["attn_dropout"],
        ff_dropout=config["ff_dropout"],
        weight_tie_layers=config["weight_tie_layers"],
        fourier_encode_data=config["fourier_encode_data"],
        self_per_cross_attn=config["self_per_cross_attn"],
        final_classifier_head=config["final_classifier_head"]
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    from pytorch_optimizer import Lamb
    optimizer = Lamb(model.parameters(), lr=config["learning_rate"])
    
    for epoch in range(config["num_epochs"]):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data = data.to(device)
            target = target.to(device)
            
            data = data.permute(0, 2, 3, 1)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            if batch_idx % config["log_interval"] == 0:
                batch_acc = 100. * correct / total
                print(
                    f"Epoch {epoch+1}/{config['num_epochs']}, "
                    f"Batch {batch_idx}, "
                    f"Loss: {loss.item():.4f}, "
                    f"Acc: {batch_acc:.2f}%"
                )
                wandb.log({
                    "train/batch_loss": loss.item(),
                    "train/batch_acc": batch_acc,
                    "epoch": epoch + 1,
                    "batch": batch_idx + epoch * len(train_loader)
                })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        print(f"Epoch {epoch+1} completed - Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%")
        wandb.log({
            "train/epoch_loss": epoch_loss,
            "train/epoch_acc": epoch_acc,
            "epoch": epoch + 1
        })
        
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data = data.to(device)
                target = target.to(device)
                
                data = data.permute(0, 2, 3, 1)
                
                output = model(data)
                loss = criterion(output, target)
                
                test_loss += loss.item()
                _, predicted = output.max(1)
                test_total += target.size(0)
                test_correct += predicted.eq(target).sum().item()
        
        test_loss = test_loss / len(test_loader)
        test_acc = 100. * test_correct / test_total
        print(f"Epoch {epoch+1} - Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
        wandb.log({
            "test/epoch_loss": test_loss,
            "test/epoch_acc": test_acc,
            "epoch": epoch + 1
        })
    
    print("Training completed!")
    wandb.finish()

