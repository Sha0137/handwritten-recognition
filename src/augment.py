import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

def random_rotation(img, max_angle=15):
    angle = random.uniform(-max_angle, max_angle)
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=255)

def random_translate(img, max_shift=3):
    xshift = random.randint(-max_shift, max_shift)
    yshift = random.randint(-max_shift, max_shift)
    return img.transform(img.size, Image.AFFINE, (1, 0, xshift, 0, 1, yshift), fillcolor=255)

def random_noise(img, amount=0.02):
    arr = np.array(img).astype(np.float32)
    noise = np.random.randn(*arr.shape) * 255 * amount
    arr = arr + noise
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def random_contrast(img, lower=0.8, upper=1.2):
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(random.uniform(lower, upper))

def augment_image(img, apply_prob=0.5):
    """
    img: PIL.Image grayscale 'L'
    apply_prob: probability to apply each augmentation
    """
    if random.random() < apply_prob:
        img = random_rotation(img)
    if random.random() < apply_prob:
        img = random_translate(img)
    if random.random() < apply_prob:
        img = random_noise(img)
    if random.random() < apply_prob:
        img = random_contrast(img)
    # optional blur/sharpen
    if random.random() < (apply_prob * 0.2):
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, 1.0)))
    return img
