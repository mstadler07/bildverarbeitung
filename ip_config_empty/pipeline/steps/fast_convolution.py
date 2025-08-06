import numpy as np
from scipy.ndimage import convolve
from pipeline.steps.step import Step, StepResult

class FastConvStep(Step):

    def __init__(self, filter_kernel: np.ndarray):
        self.filter_kernel = filter_kernel

    def apply(self, input_img: np.ndarray, config: dict = None) -> StepResult:
        # Get the kernel size and calculate offset

        kernel_size = len(self.filter_kernel)
        offset = kernel_size // 2

        # Get the number of channels
        num_channels = input_img.shape[2]

        # Initialize a list to store the output images for each channel
        output_imgs = []

        # Perform convolution for each channel with zero-padding
        for i in range(num_channels):
            output_img = convolve(
                input_img[:, :, i],
                self.filter_kernel,
                mode='constant',
                cval=0.0
            )
            output_imgs.append(output_img)

        # Combine the output images into a single array with stacked channels
        combined_output_img = np.stack(output_imgs, axis=2)

        return StepResult(combined_output_img)

    def config_schema(self):
        # Define configuration schema, if needed for further configurations
        return {}