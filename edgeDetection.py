
from __future__ import annotations
import io
import os
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

IMAGE_URLS = [
    "https://i2.pickpik.com/photos/294/136/908/eagle-bird-outside-beak-preview.jpg",
    "https://images.pexels.com/photos/11254779/pexels-photo-11254779.jpeg",
    "https://images.pexels.com/photos/60116/seagull-flight-bird-beach-60116.jpeg",
    "https://c1.peakpx.com/wallpaper/443/134/552/parrot-bird-animal-pet-beak-feather-wallpaper-preview.jpg",
    "https://images.pexels.com/photos/11254779/pexels-photo-11254779.jpeg",
]

FALLBACK_URLS = [
    "https://upload.wikimedia.org/wikipedia/commons/8/8d/House_sparrow_male_in_Prospect_Park_%2847040%29.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/0/02/Cyanocitta_cristata_-Florida-8.jpg",
]

TARGET_SIZE = (256, 256)  # (H, W) for stacking into one ndarray



def load_grayscale_from_url(url: str, timeout: int = 25) -> np.ndarray:
    """
    Downloads an image from a URL using urllib and returns grayscale float32 array in [0,1].
    """
    req = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )
    with urlopen(req, timeout=timeout) as resp:
        data = resp.read()

    img = Image.open(io.BytesIO(data)).convert("L")  # grayscale
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def resize_to(im: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """
    Resize grayscale image ndarray to (H,W) using PIL.
    """
    H, W = size_hw
    pil = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8), mode="L")
    pil = pil.resize((W, H))  # PIL uses (W,H)
    return np.asarray(pil, dtype=np.float32) / 255.0


def load_5_images(urls: list[str]) -> np.ndarray:
    """
    Attempts to load exactly 5 images (with duplicates allowed).
    If a URL fails, it will try fallback URLs.
    Returns ndarray of shape (5, H, W).
    """
    images: list[np.ndarray] = []

    all_urls = list(urls) + FALLBACK_URLS

    i = 0
    while len(images) < 5 and i < len(all_urls):
        url = all_urls[i]
        i += 1
        try:
            im = load_grayscale_from_url(url)
            im = resize_to(im, TARGET_SIZE)
            images.append(im)
            print(f"Loaded {len(images)}/5:", url)
        except (HTTPError, URLError, OSError) as e:
            print("Skipping URL (failed):", url)
            print("  Reason:", repr(e))

    if len(images) < 5:
        raise RuntimeError(
            f"Could only load {len(images)} images. "
            f"Add more working URLs or allow local files."
        )

    return np.stack(images, axis=0)



Gx = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]], dtype=np.float32)

Gy = np.array([[-1, -2, -1],
               [ 0,  0,  0],
               [ 1,  2,  1]], dtype=np.float32)


def convolve2d_3x3(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Simple 2D convolution for a 3x3 kernel using reflect padding.
    Returns same shape as image.
    """
    H, W = image.shape
    padded = np.pad(image, 1, mode="reflect")
    out = np.zeros((H, W), dtype=np.float32)

    for r in range(H):
        for c in range(W):
            patch = padded[r:r+3, c:c+3]
            out[r, c] = float(np.sum(patch * kernel))
    return out


def sobel_maps(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    batch: (N,H,W)
    2A: fx = conv(batch, Gx)
    2B: fy = conv(batch, Gy)
    2C: mag = sqrt(fx^2 + fy^2) element-wise
    """
    N, H, W = batch.shape
    fx = np.empty((N, H, W), dtype=np.float32)
    fy = np.empty((N, H, W), dtype=np.float32)
    mag = np.empty((N, H, W), dtype=np.float32)

    for i in range(N):
        fx[i] = convolve2d_3x3(batch[i], Gx)
        fy[i] = convolve2d_3x3(batch[i], Gy)
        mag[i] = np.sqrt(fx[i] ** 2 + fy[i] ** 2)

    return fx, fy, mag


def show_feature_maps(batch: np.ndarray, fx: np.ndarray, fy: np.ndarray, mag: np.ndarray) -> None:
    for i in range(batch.shape[0]):
        fig, ax = plt.subplots(1, 4, figsize=(14, 4))

        ax[0].imshow(batch[i], cmap="gray")
        ax[0].set_title("Original (grayscale)")
        ax[0].axis("off")

        ax[1].imshow(fx[i], cmap="gray")
        ax[1].set_title("Sobel Gx")
        ax[1].axis("off")

        ax[2].imshow(fy[i], cmap="gray")
        ax[2].set_title("Sobel Gy")
        ax[2].axis("off")

        ax[3].imshow(mag[i], cmap="gray")
        ax[3].set_title("Magnitude sqrt(Gx²+Gy²)")
        ax[3].axis("off")

        plt.tight_layout()
        plt.show()


def main() -> None:
    # Step 1A + 1B
    batch = load_5_images(IMAGE_URLS)
    print("Images ndarray shape:", batch.shape)  # (5, H, W)

    # Step 2A/2B/2C
    fx, fy, mag = sobel_maps(batch)

    # Step 3
    show_feature_maps(batch, fx, fy, mag)


if __name__ == "__main__":
    main()
