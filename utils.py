import tensorflow as tf
from tensorflow.keras import backend as K
import pandas as pd
from glob import glob
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import numpy as np

# ==============================================================================
# Metrics and Loss Functions
# ==============================================================================

def dice_coef(y_true, y_pred, smooth=100):
    """
    Dice coefficient metric.
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred, smooth=100):
    """
    Dice loss function (1 - dice_coef).
    Note: original code used -dice_coef.
    """
    return -dice_coef(y_true, y_pred, smooth)

def iou_coef(y_true, y_pred, smooth=100):
    """
    Intersection over Union (IoU) metric.
    """
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true + y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


# ==============================================================================
# Data Preprocessing and Loading
# ==============================================================================

def create_df(data_dir):
    """
    Creates a DataFrame containing paths for images and masks.
    """
    masks_paths = glob(f'{data_dir}/*/*_mask*')
    images_paths = [p.replace('_mask', '') for p in masks_paths]
    return pd.DataFrame({'images_paths': images_paths, 'masks_paths': masks_paths})

def split_df(df, random_state=42):
    """
    Splits the DataFrame into train, validation, and test sets.
    """
    train_df, temp_df = train_test_split(df, train_size=0.8, random_state=random_state)
    valid_df, test_df = train_test_split(temp_df, train_size=0.5, random_state=random_state)
    return train_df, valid_df, test_df

def create_gens(df, aug_dict, img_size=(256, 256), batch_size=40, seed=1):
    """
    Creates data generators for training with given augmentation dictionary.
    """
    img_gen = ImageDataGenerator(**aug_dict)
    msk_gen = ImageDataGenerator(**aug_dict)

    image_gen = img_gen.flow_from_dataframe(
        df, x_col='images_paths', class_mode=None, color_mode='rgb', 
        target_size=img_size, batch_size=batch_size, seed=seed
    )

    mask_gen = msk_gen.flow_from_dataframe(
        df, x_col='masks_paths', class_mode=None, color_mode='grayscale', 
        target_size=img_size, batch_size=batch_size, seed=seed
    )

    for (img, msk) in zip(image_gen, mask_gen):
        img = img / 255.0
        msk = msk / 255.0
        msk[msk > 0.5] = 1
        msk[msk <= 0.5] = 0
        yield (img, msk)

def preprocess_image(image_path, target_size=(256, 256)):
    """
    Preprocess an image for inference.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from {image_path}")
    img_resized = cv2.resize(img, target_size)
    img_normalized = img_resized / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0) # Add batch dimension
    return img_batch
