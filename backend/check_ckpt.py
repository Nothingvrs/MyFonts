import torch

best = torch.load("D:/MyFonts_checkpoints/best_model.pth", map_location="cpu", weights_only=False)
latest = torch.load("D:/MyFonts_checkpoints/latest_model.pth", map_location="cpu", weights_only=False)

print("=== Best checkpoint ===")
print(f"Epoch: {best['epoch']}")
batch_idx = best.get('batch_idx', 0)
if batch_idx > 0:
    print(f"Batch: {batch_idx} (mid-epoch)")
print(f"Val acc: {best.get('val_acc', best.get('best_acc', 0)):.2f}%")
print(f"Val top3: {best.get('val_top3', 0):.2f}%")
print(f"Classes: {best['num_classes']}")

print("\n=== Latest checkpoint ===")
print(f"Epoch: {latest['epoch']}")
batch_idx = latest.get('batch_idx', 0)
if batch_idx > 0:
    print(f"Batch: {batch_idx} (mid-epoch)")
print(f"Val acc: {latest.get('val_acc', latest.get('best_acc', 0)):.2f}%")
print(f"Val top3: {latest.get('val_top3', 0):.2f}%")
