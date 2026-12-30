"""Creates sample_brain.nii.gz: a fake head with one bright ball, for testing."""
import nibabel as nib
import numpy as np
x, y, z = np.ogrid[-48:48, -48:48, -32:32]
vol = np.zeros((96, 96, 64), np.float32)
vol[(x/40)**2 + (y/44)**2 + (z/28)**2 < 1] = 100
vol[(x-14)**2 + (y+10)**2 + (z-4)**2 < 81] = 220
nib.save(nib.Nifti1Image(vol, np.diag([1, 1, 2, 1])), "sample_brain.nii.gz")
print("Saved sample_brain.nii.gz")
