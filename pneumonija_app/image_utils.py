"""Učitavanje i priprema RTG snimaka.
"""
import io

import cv2
import numpy as np
from PIL import Image

DICOM_EXTENSIONS = ('.dcm', '.dicom')


def read_image(file_bytes, filename):
    """Učitava PNG/JPG ili DICOM snimak.

    Vraća (img, info): img je 2D float32 niz (sivi tonovi), a info rečnik sa
    dodatnim podacima (pol i starost iz DICOM-a, upozorenje za slike u boji).
    """
    info = {}
    if filename.lower().endswith(DICOM_EXTENSIONS):
        import pydicom

        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        img = ds.pixel_array.astype(np.float32)
        if img.ndim == 3:                       # DICOM u boji -> sivi tonovi
            img = img.mean(axis=-1)
        if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1':
            img = img.max() - img               # invertovani snimci
        if getattr(ds, 'PatientSex', None):
            info['Pol'] = str(ds.PatientSex)
        if getattr(ds, 'PatientAge', None):
            info['Starost'] = str(ds.PatientAge)
    else:
        pil = Image.open(io.BytesIO(file_bytes))
        rgb = np.asarray(pil.convert('RGB')).astype(np.float32)
        # RTG snimak je crno-beli: ako se kanali bitno razlikuju, slika je u boji
        info['is_color'] = bool(np.abs(rgb[..., 0] - rgb[..., 1]).mean() > 8
                                or np.abs(rgb[..., 1] - rgb[..., 2]).mean() > 8)
        img = np.asarray(pil.convert('L')).astype(np.float32)
    return img, info


def to_model_array(img, size):
    """Min-max normalizacija na 0–255 i smanjenje na size×size (kao u treniranju)."""
    img = (img - img.min()) / (img.max() - img.min() + 1e-8) * 255
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.uint8)


def overlay_cam(gray_uint8, cam, alpha=0.4, display_size=512):
    """Preklapa Grad-CAM toplotnu mapu preko snimka. Vraća RGB sliku za prikaz."""
    base = cv2.resize(gray_uint8, (display_size, display_size), interpolation=cv2.INTER_CUBIC)
    base_rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    cam_big = cv2.resize(cam.astype(np.float32), (display_size, display_size), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(np.clip(cam_big, 0, 1) * 255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    # Boja se dodaje samo tamo gde je mapa aktivna; ostatak snimka ostaje neizmenjen
    weight = (alpha * np.clip(cam_big, 0, 1))[..., None]
    out = base_rgb.astype(np.float32) * (1 - weight) + heat.astype(np.float32) * weight
    return out.astype(np.uint8)


def display_image(img, display_size=512):
    """Snimak za prikaz, u istom (kvadratnom) obliku koji vidi model."""
    img8 = to_model_array(img, display_size)
    return img8
