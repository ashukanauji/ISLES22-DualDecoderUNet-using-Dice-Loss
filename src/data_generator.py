import os
import numpy as np
import nibabel as nib
import cv2
from tensorflow.keras.utils import Sequence
from .utils import Crop_or_pad_image
from tqdm import tqdm

class DataGeneratorDual(Sequence):
    def __init__(self, slice_list, dim=(128, 128), batch_size=16,
                 raw_path=None, mask_path=None, shuffle=False):
        self.dim = dim
        self.batch_size = batch_size
        self.slice_list = slice_list
        self.raw_path = raw_path
        self.mask_path = mask_path
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.slice_list) / self.batch_size))

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.slice_list))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        batch_slice_list = [self.slice_list[k] for k in indexes]
        X, y = self.__data_generation(batch_slice_list)
        return X, y

    def __data_generation(self, batch_slice_list):
        X_batch = []
        y_seg_batch = []
        y_bnd_batch = []
        kernel = np.ones((3,3), np.uint8)

        for (patient_id, slice_idx) in batch_slice_list:
            try:
                case_raw_dir = os.path.join(self.raw_path, patient_id, 'ses-0001', f'{patient_id}_ses-0001_dwi.nii.gz')
                case_mask_dir = os.path.join(self.mask_path, patient_id, 'ses-0001', f'{patient_id}_ses-0001_msk.nii.gz')

                dwi_vol = nib.load(case_raw_dir).get_fdata()
                msk_vol = nib.load(case_mask_dir).get_fdata()

                img = dwi_vol[:, :, slice_idx]
                mask = msk_vol[:, :, slice_idx]

                img = Crop_or_pad_image(img, self.dim, interpolation=cv2.INTER_LINEAR)
                img = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)

                mask = Crop_or_pad_image(mask, self.dim, interpolation=cv2.INTER_NEAREST)
                y_seg_mask = (mask > 0.5).astype('float32')

                dilated_mask = cv2.dilate(y_seg_mask, kernel, iterations=1)
                eroded_mask = cv2.erode(y_seg_mask, kernel, iterations=1)
                boundary = dilated_mask - eroded_mask

                X_batch.append(img)
                y_seg_batch.append(y_seg_mask)
                y_bnd_batch.append(boundary)

            except Exception as e:
                print(f"Warning: Error loading {patient_id} slice {slice_idx}: {e}. Skipping.")

        X = np.expand_dims(np.array(X_batch), axis=-1).astype('float32')
        y_seg = np.expand_dims(np.array(y_seg_batch), axis=-1).astype('float32')
        y_bnd = np.expand_dims(np.array(y_bnd_batch), axis=-1).astype('float32')

        return X, {"seg_output": y_seg, "boundary_output": y_bnd}
