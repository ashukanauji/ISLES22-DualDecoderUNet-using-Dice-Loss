import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (Input, Conv2D, Conv2DTranspose, MaxPooling2D, concatenate,
                                     BatchNormalization, Activation, Dropout)
from tensorflow.keras.models import Model

def unet_block(input_tensor, num_filters):
    x = Conv2D(num_filters, (3, 3), padding="same")(input_tensor)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Conv2D(num_filters, (3, 3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x

def DualDecoderUNet(input_shape=(128, 128, 1), num_classes=1, base_filters=32):
    inputs = Input(input_shape)
    features = base_filters

    # Encoder
    enc1 = unet_block(inputs, features)
    pool1 = MaxPooling2D(pool_size=(2, 2))(enc1)
    pool1 = Dropout(0.25)(pool1)

    enc2 = unet_block(pool1, features * 2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(enc2)
    pool2 = Dropout(0.25)(pool2)

    enc3 = unet_block(pool2, features * 4)
    pool3 = MaxPooling2D(pool_size=(2, 2))(enc3)
    pool3 = Dropout(0.25)(pool3)

    enc4 = unet_block(pool3, features * 8)
    pool4 = MaxPooling2D(pool_size=(2, 2))(enc4)
    pool4 = Dropout(0.25)(pool4)

    # Bottleneck
    bottleneck = unet_block(pool4, features * 16)
    bottleneck = Dropout(0.5)(bottleneck)

    # Decoder 1 (Segmentation)
    up4_seg = Conv2DTranspose(features * 8, (2, 2), strides=(2, 2), padding="same")(bottleneck)
    dec4_seg = concatenate([up4_seg, enc4])
    dec4_seg = unet_block(dec4_seg, features * 8)

    up3_seg = Conv2DTranspose(features * 4, (2, 2), strides=(2, 2), padding="same")(dec4_seg)
    dec3_seg = concatenate([up3_seg, enc3])
    dec3_seg = unet_block(dec3_seg, features * 4)

    up2_seg = Conv2DTranspose(features * 2, (2, 2), strides=(2, 2), padding="same")(dec3_seg)
    dec2_seg = concatenate([up2_seg, enc2])
    dec2_seg = unet_block(dec2_seg, features * 2)

    up1_seg = Conv2DTranspose(features, (2, 2), strides=(2, 2), padding="same")(dec2_seg)
    dec1_seg = concatenate([up1_seg, enc1])
    dec1_seg = unet_block(dec1_seg, features)

    seg_output = Conv2D(num_classes, (1, 1), activation="sigmoid", name="seg_output")(dec1_seg)

    # Decoder 2 (Boundary)
    up4_bnd = Conv2DTranspose(features * 8, (2, 2), strides=(2, 2), padding="same")(bottleneck)
    dec4_bnd = concatenate([up4_bnd, enc4])
    dec4_bnd = unet_block(dec4_bnd, features * 8)

    up3_bnd = Conv2DTranspose(features * 4, (2, 2), strides=(2, 2), padding="same")(dec4_bnd)
    dec3_bnd = concatenate([up3_bnd, enc3])
    dec3_bnd = unet_block(dec3_bnd, features * 4)

    up2_bnd = Conv2DTranspose(features * 2, (2, 2), strides=(2, 2), padding="same")(dec3_bnd)
    dec2_bnd = concatenate([up2_bnd, enc2])
    dec2_bnd = unet_block(dec2_bnd, features * 2)

    up1_bnd = Conv2DTranspose(features, (2, 2), strides=(2, 2), padding="same")(dec2_bnd)
    dec1_bnd = concatenate([up1_bnd, enc1])
    dec1_bnd = unet_block(dec1_bnd, features)

    boundary_output = Conv2D(num_classes, (1, 1), activation="sigmoid", name="boundary_output")(dec1_bnd)

    return Model(inputs=inputs, outputs=[seg_output, boundary_output])


# Dice helpers
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)
