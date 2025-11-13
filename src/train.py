import os
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from data_generator import DataGeneratorDual
from model import DualDecoderUNet, dice_loss, dice_coef
from utils import build_patient_slice_map
import matplotlib.pyplot as plt

# === CONFIG (edit as needed) ===
TRAIN_DATASET_PATH = os.environ.get('ISLES_RAW', '/home/user/Tf_script/dataset/datasetISLES22/ISLES22/rawdata')
TRAINMask_DATASET_PATH = os.environ.get('ISLES_DERIV', '/home/user/Tf_script/dataset/datasetISLES22/ISLES22/derivatives')
IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-4

def main():
    print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))

    # Build patient->slices map
    patient_to_slices_map, total_slices = build_patient_slice_map(TRAIN_DATASET_PATH, TRAINMask_DATASET_PATH)
    patients_with_slices = list(patient_to_slices_map.keys())
    print(f"Found {len(patients_with_slices)} patients with valid lesion slices. Total slices: {total_slices}")

    # Patient-level split
    train_val_patients, test_patients = train_test_split(patients_with_slices, test_size=0.2, random_state=42)
    train_patients, val_patients = train_test_split(train_val_patients, test_size=0.25, random_state=42)

    def create_slice_list(patient_id_list, patient_map):
        slice_list = []
        for patient_id in patient_id_list:
            if patient_id in patient_map:
                for slice_idx in patient_map[patient_id]:
                    slice_list.append((patient_id, slice_idx))
        return slice_list

    train_slices = create_slice_list(train_patients, patient_to_slices_map)
    val_slices = create_slice_list(val_patients, patient_to_slices_map)
    test_slices = create_slice_list(test_patients, patient_to_slices_map)

    print(f"Training on {len(train_slices)} slices, validating on {len(val_slices)}, testing on {len(test_slices)}")

    train_gen = DataGeneratorDual(train_slices, dim=(IMG_SIZE, IMG_SIZE),
                                  raw_path=TRAIN_DATASET_PATH, mask_path=TRAINMask_DATASET_PATH,
                                  batch_size=BATCH_SIZE, shuffle=True)
    val_gen = DataGeneratorDual(val_slices, dim=(IMG_SIZE, IMG_SIZE),
                                raw_path=TRAIN_DATASET_PATH, mask_path=TRAINMask_DATASET_PATH,
                                batch_size=BATCH_SIZE, shuffle=False)
    test_gen = DataGeneratorDual(test_slices, dim=(IMG_SIZE, IMG_SIZE),
                                 raw_path=TRAIN_DATASET_PATH, mask_path=TRAINMask_DATASET_PATH,
                                 batch_size=BATCH_SIZE, shuffle=False)

    model = DualDecoderUNet((IMG_SIZE, IMG_SIZE, 1))
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss={"seg_output": dice_loss, "boundary_output": dice_loss},
        loss_weights={"seg_output": 1.0, "boundary_output": 0.25},
        metrics={"seg_output": dice_coef, "boundary_output": dice_coef}
    )

    model.summary()

    # Callbacks
    checkpoint = tf.keras.callbacks.ModelCheckpoint("UNet_DualDecoder_best.h5",
                                                    monitor="val_seg_output_dice_coef",
                                                    save_best_only=True, mode="max", verbose=1)
    csv_logger = tf.keras.callbacks.CSVLogger("UNet_DualDecoder_log.csv")
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor="val_seg_output_dice_coef",
                                                      patience=20, verbose=1, mode="max", restore_best_weights=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_seg_output_dice_coef",
                                                     factor=0.2, patience=5, mode="max", verbose=1, min_lr=1e-7)

    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS,
              callbacks=[checkpoint, csv_logger, early_stopping, reduce_lr], verbose=1)

    # Evaluate on test set
    print("\nEvaluating model on the test set...")
    test_metrics = model.evaluate(test_gen, verbose=1)
    print("Test metrics:", test_metrics)

    model.save("UNet_DualDecoder_final.h5")
    print("Saved final model: UNet_DualDecoder_final.h5")

    # Plot sample predictions
    print("\nGenerating and saving prediction plots for test samples...")
    try:
        X_test_batch, y_test_batch = test_gen[0]
        y_seg_true = y_test_batch['seg_output']
        y_bnd_true = y_test_batch['boundary_output']
        predictions = model.predict(X_test_batch)
        y_seg_pred = predictions[0]
        y_bnd_pred = predictions[1]
        num_samples_to_plot = min(15, BATCH_SIZE)
        for i in range(num_samples_to_plot):
            plt.figure(figsize=(20, 4))
            plt.subplot(1, 5, 1)
            plt.imshow(X_test_batch[i, :, :, 0], cmap='gray')
            plt.title("Original Image")
            plt.axis('off')
            plt.subplot(1, 5, 2)
            plt.imshow(y_seg_true[i, :, :, 0], cmap='gray')
            plt.title("True Mask")
            plt.axis('off')
            plt.subplot(1, 5, 3)
            plt.imshow(y_seg_pred[i, :, :, 0] > 0.5, cmap='gray')
            plt.title("Predicted Mask")
            plt.axis('off')
            plt.subplot(1, 5, 4)
            plt.imshow(y_bnd_true[i, :, :, 0], cmap='gray')
            plt.title("True Boundary")
            plt.axis('off')
            plt.subplot(1, 5, 5)
            plt.imshow(y_bnd_pred[i, :, :, 0] > 0.5, cmap='gray')
            plt.title("Predicted Boundary")
            plt.axis('off')
            plot_filename = f"test_prediction_sample_{i}.png"
            plt.savefig(plot_filename)
            plt.close()
        print(f"✅ Saved {num_samples_to_plot} prediction plots.")
    except Exception as e:
        print(f"Error during plot generation: {e}")

if __name__ == '__main__':
    main()
