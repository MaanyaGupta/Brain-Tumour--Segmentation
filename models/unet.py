import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Activation, BatchNormalization, Conv2D, 
    Conv2DTranspose, MaxPooling2D, concatenate
)

def unet(input_size=(256, 256, 3)):
    """
    Creates a U-Net model for image segmentation.
    
    Args:
        input_size (tuple): The size of the input images (height, width, channels).
        
    Returns:
        keras.models.Model: The compiled U-Net model.
    """
    inputs = Input(input_size)
    
    # Encoder (Downsampling)
    c1 = Conv2D(64, (3, 3), padding="same")(inputs)
    c1 = Activation("relu")(c1)
    c1 = Conv2D(64, (3, 3), padding="same")(c1)
    c1 = BatchNormalization()(c1)
    c1 = Activation("relu")(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(128, (3, 3), padding="same")(p1)
    c2 = Activation("relu")(c2)
    c2 = Conv2D(128, (3, 3), padding="same")(c2)
    c2 = BatchNormalization()(c2)
    c2 = Activation("relu")(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = Conv2D(256, (3, 3), padding="same")(p2)
    c3 = Activation("relu")(c3)
    c3 = Conv2D(256, (3, 3), padding="same")(c3)
    c3 = BatchNormalization()(c3)
    c3 = Activation("relu")(c3)
    p3 = MaxPooling2D((2, 2))(c3)

    c4 = Conv2D(512, (3, 3), padding="same")(p3)
    c4 = Activation("relu")(c4)
    c4 = Conv2D(512, (3, 3), padding="same")(c4)
    c4 = BatchNormalization()(c4)
    c4 = Activation("relu")(c4)
    p4 = MaxPooling2D((2, 2))(c4)

    # Bottleneck
    c5 = Conv2D(1024, (3, 3), padding="same")(p4)
    c5 = Activation("relu")(c5)
    c5 = Conv2D(1024, (3, 3), padding="same")(c5)
    c5 = BatchNormalization()(c5)
    c5 = Activation("relu")(c5)

    # Decoder (Upsampling)
    u6 = concatenate([Conv2DTranspose(512, (2, 2), strides=(2, 2), padding="same")(c5), c4])
    c6 = Conv2D(512, (3, 3), padding="same")(u6)
    c6 = Activation("relu")(c6)
    c6 = Conv2D(512, (3, 3), padding="same")(c6)
    c6 = BatchNormalization()(c6)
    c6 = Activation("relu")(c6)

    u7 = concatenate([Conv2DTranspose(256, (2, 2), strides=(2, 2), padding="same")(c6), c3])
    c7 = Conv2D(256, (3, 3), padding="same")(u7)
    c7 = Activation("relu")(c7)
    c7 = Conv2D(256, (3, 3), padding="same")(c7)
    c7 = BatchNormalization()(c7)
    c7 = Activation("relu")(c7)

    u8 = concatenate([Conv2DTranspose(128, (2, 2), strides=(2, 2), padding="same")(c7), c2])
    c8 = Conv2D(128, (3, 3), padding="same")(u8)
    c8 = Activation("relu")(c8)
    c8 = Conv2D(128, (3, 3), padding="same")(c8)
    c8 = BatchNormalization()(c8)
    c8 = Activation("relu")(c8)

    u9 = concatenate([Conv2DTranspose(64, (2, 2), strides=(2, 2), padding="same")(c8), c1])
    c9 = Conv2D(64, (3, 3), padding="same")(u9)
    c9 = Activation("relu")(c9)
    c9 = Conv2D(64, (3, 3), padding="same")(c9)
    c9 = BatchNormalization()(c9)
    c9 = Activation("relu")(c9)

    # Output layer
    outputs = Conv2D(1, (1, 1), activation="sigmoid")(c9)
    
    return Model(inputs=[inputs], outputs=[outputs], name="unet_model")
