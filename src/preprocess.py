import numpy as np
import cv2
import torch
from PIL import Image

def ensure_grayscale(img):
    if img.mode != "L":
        return img.convert("L")
    return img

def resize_keep_aspect(img, target_size=28):
    # img: PIL.Image in L
    w, h = img.size
    scale = target_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.ANTIALIAS)
    # paste onto white canvas
    canvas = Image.new("L", (target_size, target_size), color=255)
    x = (target_size - new_w) // 2
    y = (target_size - new_h) // 2
    canvas.paste(img, (x, y))
    return canvas

def normalize_array(arr):
    # arr expected 0-255, convert to [-1,1] as used in transforms earlier
    arr = arr.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr

def deskew_image(arr):
    # arr: numpy array grayscale 0..255
    # Use image moments to deskew
    moments = cv2.moments(arr)
    if abs(moments["mu02"]) < 1e-2:
        return arr
    skew = moments["mu11"] / moments["mu02"]
    M = np.array([[1, skew, -0.5 * 28 * skew],
                  [0, 1, 0]], dtype=np.float32)
    arr = cv2.warpAffine(arr, M, (arr.shape[1], arr.shape[0]), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return arr

def preprocess_image_to_tensor(path_or_pil, target_size=28):
    """
    Returns tensor of shape [1,1,target_size,target_size], dtype float32
    normalized to (x-0.5)/0.5 like the loader uses.
    Accepts a path or PIL.Image.
    """
    if isinstance(path_or_pil, str):
        img = Image.open(path_or_pil)
    else:
        img = path_or_pil

    img = ensure_grayscale(img)
    img = resize_keep_aspect(img, target_size=target_size)
    arr = np.array(img).astype(np.uint8)
    # invert if background is dark (we expect white background, dark ink)
    if arr.mean() < 127:
        arr = 255 - arr
    arr = deskew_image(arr)
    arr = normalize_array(arr)  # now float32
    arr = np.expand_dims(arr, axis=0)  # channel axis
    arr = np.expand_dims(arr, axis=0)  # batch axis
    tensor = torch.from_numpy(arr).float()
    return tensor
