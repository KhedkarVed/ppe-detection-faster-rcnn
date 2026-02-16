import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F
import os

from ppe_dataset_detection import PPEDetectionDataset



TRAIN_IMG_DIR = "dataset/PPE-DETECTION.v2i.coco/train"
TRAIN_ANN = "dataset/PPE-DETECTION.v2i.coco/train/_annotations.coco.json"

VAL_IMG_DIR = "dataset/PPE-DETECTION.v2i.coco/valid"
VAL_ANN = "dataset/PPE-DETECTION.v2i.coco/valid/_annotations.coco.json"

SAVE_DIR = "checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)


def get_transform():
    return F.to_tensor

def collate_fn(batch):
    return tuple(zip(*batch))

# Model
def get_model(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = \
        torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features,
            num_classes
        )

    return model

# Training Function
def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)


    # Dataset
    train_dataset = PPEDetectionDataset(
        TRAIN_IMG_DIR,
        TRAIN_ANN,
        transforms=get_transform()
    )

    val_dataset = PPEDetectionDataset(
        VAL_IMG_DIR,
        VAL_ANN,
        transforms=get_transform()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn
    )


    # Model
    num_classes = 6  # background + 5 classes
    model = get_model(num_classes)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 15

    # Training Loop
    for epoch in range(num_epochs):

        model.train()
        total_loss = 0

        for images, targets in train_loader:

            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            total_loss += losses.item()

        avg_loss = total_loss / len(train_loader)

        print(f"Epoch {epoch+1}/{num_epochs}, Avg Loss: {avg_loss:.4f}")

        # Checkpoint saved after every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(
                SAVE_DIR,
                f"ppe_detector_epoch_{epoch+1}.pth"
            )
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")

    # Save model
    final_model_path = os.path.join(SAVE_DIR, "ppe_detector_final.pth")
    torch.save(model.state_dict(), final_model_path)

    print("\nFinal model saved as:", final_model_path)


# Run Training
if __name__ == "__main__":
    train()