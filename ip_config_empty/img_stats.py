import numpy as np
import skimage.measure


def compute_img_stats(input_img: np.ndarray):
    return {
        'dims': compute_dims(input_img),
        'mean': compute_mean(input_img),
        'histo': compute_histogram(input_img),
        'entropy': compute_entropy(input_img)
    }


def compute_dims(input_img: np.ndarray) -> tuple[float, float]:
    return input_img.shape[0], input_img.shape[1]

def compute_mean(input_img: np.ndarray) -> list[float]:
    if len(input_img.shape) == 2:
        mean_value = np.mean(input_img)
        return [mean_value]
    elif len(input_img.shape) == 3:
        means = np.mean(input_img, axis=(0,1))
        return means.tolist()

def compute_histogram(input_img) -> list[tuple]:
    num_bins = 256
    num_channels = input_img.shape[2]
    histograms = []

    for channel in range(num_channels):
        histogram = np.histogram(input_img[:, :, channel], bins=num_bins, range=(0,num_bins))
        histograms.append(histogram)

    return histograms


def compute_entropy(input_img) -> list[float]:
    num_channels = input_img.shape[2]
    entropies = []

    for i in range(0, num_channels):
        entropies.append(skimage.measure.shannon_entropy(input_img[:, :, i]))

    return entropies
