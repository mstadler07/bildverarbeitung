import numpy as np
from pipeline.steps.step import Step, StepResult


class SlowConvStep(Step):

    def __init__(self, filter_kernel: np.ndarray):
        self.filter_kernel = filter_kernel

    def apply(self, input_img: np.ndarray, config: dict = None) -> StepResult:
        # Get the kernel size and calculate offset
        self.filter_kernel = np.flip(self.filter_kernel)
        kernel_size = len(self.filter_kernel)
        offset = kernel_size // 2

        padding_offset = 0
        if self.filter_kernel.shape[0] % 2 == 0:
            padding_offset = int((self.filter_kernel.shape[0] / 2)) - 1
        else:
            padding_offset = int(self.filter_kernel.shape[0] / 2)

        # Get image dimensions
        img_height, img_width, num_channels = input_img.shape

        # Create a padded version of the input image with zeros
        padded_img = np.pad(
            input_img,
            pad_width=((offset, offset), (offset, offset), (0, 0)),
            mode='constant',
            constant_values=0
        )

        # Initialize output images for each channel
        output_imgs = []

        # Perform the convolution
        for i in range(num_channels):
            output_img = np.empty((img_height, img_width))
            for x in range(img_width):
                for y in range(img_height):
                    convolution_sum = 0.
                    # Iterate over the kernel
                    for kx in range(kernel_size):
                        for ky in range(kernel_size):
                            # Compute the corresponding pixel positions in the padded image with offset for different kernel forms
                            ix = x + kx + (offset - padding_offset)
                            iy = y + ky + (offset - padding_offset)

                            # Retrieve the pixel value and corresponding kernel weight
                            pixel = padded_img[iy, ix, i]
                            weight = self.filter_kernel[ky, kx]
                            # Multiply and add
                            convolution_sum += pixel * weight
                    output_img[y, x] = convolution_sum

            output_imgs.append(output_img)

        # Combine the output images into a single array with stacked channels
        combined_output_img = np.stack(output_imgs, axis=2)
        # No need to crop, as we directly calculate output_img to be the size of the input image
        return StepResult(combined_output_img)

    def config_schema(self):
        return {}