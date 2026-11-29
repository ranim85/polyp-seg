"""Affiche les dimensions des tenseurs du U-Net (ResNet34) : à utiliser pour le schéma d'architecture."""
import torch
import segmentation_models_pytorch as smp

B, H, W = 2, 352, 352
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).eval()
x = torch.randn(B, 3, H, W)

with torch.no_grad():
    feats = model.encoder(x)
    print("ENCODEUR (resnet34)")
    names = ["entrée", "stem conv 7x7 s2", "layer1", "layer2", "layer3", "layer4 (bottleneck)"]
    for n, f in zip(names, feats):
        print(f"  {n:<22} {tuple(f.shape)}")

    # Les versions récentes de smp attendent *features ; les anciennes, une liste
    try:
        dec = model.decoder(feats)
    except TypeError:
        dec = model.decoder(*feats)
    print("DÉCODEUR (sortie)       ", tuple(dec.shape))
    logits = model.segmentation_head(dec)
    print("TÊTE 1x1 (logits)       ", tuple(logits.shape))

# Perte Dice + BCE (voir src/losses.py quand il sera écrit, jour 3)
y = (torch.rand(B, 1, H, W) > 0.9).float()
bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
p = torch.sigmoid(logits)
inter = (p * y).sum((1, 2, 3))
dice = 1 - ((2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()
print(f"BCE={bce.item():.3f}  Dice loss={dice.item():.3f}  total={(bce + dice).item():.3f}")
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Paramètres : {n_params:.1f} M")
