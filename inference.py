import os
import argparse
import cv2
import numpy as np
from tensorflow.keras.models import load_model

from utils import dice_coef, dice_loss, iou_coef, preprocess_image

def load_trained_model(model_path):
    """
    Loading unet model with custom objects.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    print(f"Loading model from {model_path}...")
    # Map the custom metrics/losses
    custom_objects = {
        'dice_coef': dice_coef,
        'dice_loss': dice_loss,
        'iou_coef': iou_coef
    }
    
    model = load_model(model_path, custom_objects=custom_objects)
    return model

def infer(model, image_path, output_path, threshold=0.5):
    """
    Run inference on an image and save the predicted mask.
    """
    print(f"Preprocessing image: {image_path}")
    img_batch = preprocess_image(image_path)

    print("Predicting mask...")
    prediction = model.predict(img_batch)
    
    # Binarize output
    pred_binary = (prediction > threshold).astype(np.uint8)
    
    # Squeeze batch dimension and scale to 255 for saving
    result_image = np.squeeze(pred_binary) * 255
    
    # Save the output image
    cv2.imwrite(output_path, result_image)
    print(f"Saved prediction to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference script for Brain Tumor Segmentation U-Net")
    parser.add_argument("--model_path", type=str, default="models/unet_best.keras", help="Path to the trained model")
    parser.add_argument("--image_path", type=str, required=True, help="Path to input image")
    parser.add_argument("--output_path", type=str, default="prediction.png", help="Path to save the output mask")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for binarizing mask prediction")
    
    args = parser.parse_args()
    
    model = load_trained_model(args.model_path)
    infer(model, args.image_path, args.output_path, args.threshold)
