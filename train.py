import os
import argparse
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.callbacks import ModelCheckpoint

from models.unet import unet
from utils import (
    create_df, split_df, create_gens, 
    dice_loss, dice_coef, iou_coef
)

def train(data_dir, epochs, batch_size, model_save_path):
    """
    Main training pipeline.
    """
    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory {data_dir} does not exist.")

    print(f"Creating dataframe from {data_dir}...")
    df = create_df(data_dir)
    
    if df.empty:
        raise ValueError("No data found! Please check the data directory structure.")

    train_df, valid_df, test_df = split_df(df)
    print(f"Data splitted: {len(train_df)} train, {len(valid_df)} valid, {len(test_df)} test.")

    # Data augmentation for training
    tr_aug_dict = dict(
        rotation_range=0.2,
        width_shift_range=0.05,
        height_shift_range=0.05,
        shear_range=0.05,
        zoom_range=0.05,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    train_gen = create_gens(train_df, aug_dict=tr_aug_dict, batch_size=batch_size)
    valid_gen = create_gens(valid_df, aug_dict={}, batch_size=batch_size)

    # Make models directory if not exists
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    print("Building model...")
    model = unet()
    model.compile(
        optimizer=Adamax(learning_rate=0.001),
        loss=dice_loss,
        metrics=['accuracy', iou_coef, dice_coef]
    )

    callbacks = [
        ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_dice_coef',
            mode='max',
            save_best_only=True,
            verbose=1
        )
    ]

    steps_per_epoch = max(1, len(train_df) // batch_size)
    validation_steps = max(1, len(valid_df) // batch_size)

    print("Starting training...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=valid_gen,
        validation_steps=validation_steps,
        callbacks=callbacks
    )

    print(f"Training complete. Best model saved to {model_save_path}")
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net for Brain Tumor Segmentation")
    parser.add_argument("--data_dir", type=str, default="data/kaggle_3m", help="Path to dataset directory")
    parser.add_argument("--epochs", type=int, default=120, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=40, help="Batch size")
    parser.add_argument("--model_save_path", type=str, default="models/unet_best.keras", help="Path to save the best model")
    
    args = parser.parse_args()
    
    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_save_path=args.model_save_path
    )
