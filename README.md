# PPE Compliance Detection System

This project implements an end-to-end Personal Protective Equipment (PPE) compliance detection system using Faster R-CNN with a ResNet-50 backbone.

The system detects:

- Person
- Helmet
- Vest
- No Helmet
- No Vest

It determines whether a worker is eligible to enter a construction site based on detected PPE compliance.

## Features

- Fine-tuned Faster R-CNN (ResNet-50 backbone)
- Custom PPE dataset training
- Confidence-based conflict resolution logic
- Image-level compliance evaluation
- Streamlit-based deployment interface
- Dataset-level accuracy evaluation

## Model Training

The detection model was trained on a COCO-format PPE dataset with multiple workers per image. 

Post-processing logic was implemented to resolve mutually exclusive class predictions (helmet vs no-helmet, vest vs no-vest) using confidence margin comparison.

## Deployment

The system includes a Streamlit web interface that allows:

1. Image upload
2. PPE detection visualization
3. Compliance decision output (Eligible / Not Eligible)

## Project Structure

ppe-compliance-detection/
│
├── backend/
│   ├── detector.py
│   ├── logic.py
│
├── checkpoints/
│   └── ppe_detector_final.pth
│
├── app.py
├── evaluate_train_accuracy.py
├── requirements.txt
└── README.md

## Running the Application

Install dependencies:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run app.py

## Evaluation
The model was evaluated on the training dataset to compute image-level compliance accuracy.

## Author
Ved Khedkar
