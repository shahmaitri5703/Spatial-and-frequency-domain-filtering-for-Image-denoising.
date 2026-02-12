import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import fftpack
import os

# ----------------------------------
# Create Output Folder
# ----------------------------------
output_folder = "output_images"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ----------------------------------
# Load Image
# ----------------------------------
def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = img.astype(np.float64)
    return img

# ----------------------------------
# Estimate Noise
# ----------------------------------
def estimate_noise(img):
    mean = np.mean(img)
    std = np.std(img)

    print("Mean:", round(mean,2))
    print("Std Dev:", round(std,2))

    if std > 35:
        print("Estimated Noise Type: Gaussian Noise")
    else:
        print("Estimated Noise Type: Low / Salt-Pepper Noise")

# ----------------------------------
# Spatial Filters
# ----------------------------------
def mean_filter(img, k=3):
    return cv2.blur(img, (k, k))

def median_filter(img, k=3):
    return cv2.medianBlur(img.astype(np.uint8), k)

def gaussian_filter(img, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)

# ----------------------------------
# Frequency Domain Low Pass Filter
# ----------------------------------
def low_pass_filter(img, cutoff=40):
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2

    f = fftpack.fft2(img)
    fshift = fftpack.fftshift(f)

    mask = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            if np.sqrt((i - crow) ** 2 + (j - ccol) ** 2) <= cutoff:
                mask[i, j] = 1

    fshift_filtered = fshift * mask
    f_ishift = fftpack.ifftshift(fshift_filtered)
    img_back = fftpack.ifft2(f_ishift)
    img_back = np.abs(img_back)

    return img_back

# ----------------------------------
# Process Image
# ----------------------------------
def process_image(image_path):

    print("\n===================================")
    print("Processing:", image_path)

    noisy = load_image(image_path)
    base_name = os.path.splitext(image_path)[0]

    # Noise estimation
    estimate_noise(noisy)

    # Apply filters
    mean_img = mean_filter(noisy)
    median_img = median_filter(noisy)
    gaussian_img = gaussian_filter(noisy)
    freq_img = low_pass_filter(noisy)

    # Save images
    cv2.imwrite(os.path.join(output_folder, base_name + "_mean.jpg"), mean_img)
    cv2.imwrite(os.path.join(output_folder, base_name + "_median.jpg"), median_img)
    cv2.imwrite(os.path.join(output_folder, base_name + "_gaussian.jpg"), gaussian_img)
    cv2.imwrite(os.path.join(output_folder, base_name + "_freqLPF.jpg"), freq_img)

    print("Saved filtered images in:", output_folder)

    # Display
    plt.figure(figsize=(12,8))

    plt.subplot(231), plt.imshow(noisy, cmap='gray'), plt.title("Noisy"), plt.axis("off")
    plt.subplot(232), plt.imshow(mean_img, cmap='gray'), plt.title("Mean"), plt.axis("off")
    plt.subplot(233), plt.imshow(median_img, cmap='gray'), plt.title("Median"), plt.axis("off")
    plt.subplot(234), plt.imshow(gaussian_img, cmap='gray'), plt.title("Gaussian"), plt.axis("off")
    plt.subplot(235), plt.imshow(freq_img, cmap='gray'), plt.title("Frequency LPF"), plt.axis("off")

    plt.tight_layout()
    plt.show()

# ----------------------------------
# Process All Your Images
# ----------------------------------
for file in os.listdir():
    if file.endswith(".jpg") and "Maitri sandip shah" in file:
        process_image(file)
