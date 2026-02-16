import torch
import torchvision
from torchvision.transforms import functional as F
from PIL import Image
import cv2
import numpy as np
import os

from backend.logic import evaluate_image

# Class Mapping
CLASS_NAMES = {
    0: "background",
    1: "No helmet",
    2: "No vest",
    3: "Person",
    4: "helmet",
    5: "vest"
}

# Load Trained Model
def load_model(model_path, device):

    num_classes = 6

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = \
        torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features,
            num_classes
        )

    model.load_state_dict(torch.load(model_path, map_location=device))

    model.to(device)
    model.eval()

    return model

# Inference
def detect(image_path, model, device, score_thresh=0.5):

    image = Image.open(image_path).convert("RGB")
    img_tensor = F.to_tensor(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)[0]

    boxes = outputs["boxes"].cpu().numpy()
    labels = outputs["labels"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()

    detections = []

    for box, label, score in zip(boxes, labels, scores):
        if score >= score_thresh:
            detections.append({
                "box": box.astype(int),
                "label": CLASS_NAMES[label],
                "score": float(score)
            })

    return image, detections

# Draw Detections
def draw_detections(image, detections):

    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["label"]
        score = det["score"]

        # Color coding
        if label in ["helmet", "vest"]:
            color = (0, 255, 0)  # green
        elif label in ["No helmet", "No vest"]:
            color = (0, 0, 255)  # red
        else:
            color = (255, 0, 0)  # blue (Person)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            f"{label} {score:.2f}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return img

# Main Test
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = "checkpoints/ppe_detector_final.pth"
    model = load_model(model_path, device)

    test_folder = "dataset/PPE-DETECTION.v2i.coco/test"
    image_name = os.listdir(test_folder)[0]  
    image_path = os.path.join(test_folder, image_name)

    image, detections = detect(image_path, model, device)

    print("\nDetections:")
    for d in detections:
        print(d)

    print("\nPPE Evaluation:")

    evaluation = evaluate_image(detections)

    print("Persons Detected:", evaluation["Persons Detected"])
    print("Helmet Confidence:", evaluation["Helmet Confidence"])
    print("No Helmet Confidence:", evaluation["No Helmet Confidence"])
    print("Vest Confidence:", evaluation["Vest Confidence"])
    print("No Vest Confidence:", evaluation["No Vest Confidence"])
    print("Final Decision:", evaluation["Eligible"])
    print("Reason:", evaluation["Reason"])

    output_img = draw_detections(image, detections)
    cv2.imwrite("output.jpg", output_img)

    print("\nDetection result saved as output.jpg")