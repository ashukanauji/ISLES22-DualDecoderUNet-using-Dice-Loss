import cv2
import numpy as np
import os
import nibabel as nib
from tqdm import tqdm

def Crop_or_pad_image(image, target_shape=(128, 128), interpolation=cv2.INTER_LINEAR):
    height, width = image.shape[:2]
    target_height, target_width = target_shape

    if height > target_height or width > target_width:
        resized = cv2.resize(image, (target_width, target_height), interpolation=interpolation)
        return resized
    else:
        pad_height = (target_height - height) // 2
        pad_width = (target_width - width) // 2
        padded_image = np.pad(image,
                              ((pad_height, target_height - height - pad_height),
                               (pad_width, target_width - width - pad_width)),
                              mode='constant', constant_values=0)
        return padded_image

def build_patient_slice_map(raw_path, mask_path):
    all_patient_ids = sorted([os.path.basename(p.path) for p in os.scandir(raw_path) if p.is_dir()])
    patient_to_slices_map = {}
    total_slices_found = 0

    for patient_id in tqdm(all_patient_ids, desc='Patients'):
        try:
            mask_file = os.path.join(mask_path, patient_id, 'ses-0001', f'{patient_id}_ses-0001_msk.nii.gz')
            msk_vol = nib.load(mask_file).get_fdata()
            valid_slices = []
            for z in range(msk_vol.shape[2]):
                if np.sum(msk_vol[:, :, z]) > 0:
                    valid_slices.append(z)
            if valid_slices:
                patient_to_slices_map[patient_id] = valid_slices
                total_slices_found += len(valid_slices)
        except FileNotFoundError:
            print(f"Warning: Could not find mask for {patient_id}. Skipping.")
        except Exception as e:
            print(f"Error processing {patient_id}: {e}")

    return patient_to_slices_map, total_slices_found
