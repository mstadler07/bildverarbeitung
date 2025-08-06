import numpy as np
from skimage.morphology import erosion, dilation, opening, closing

from pipeline.steps.step import Step, StepResult

class MorphOpStep(Step):

    def __init__(self, filter_kernel: np.ndarray):
        self.filter_kernel = filter_kernel

    def apply(self, input_img: np.ndarray, config: dict = None) -> StepResult:

        op = config['operation']

        # iterate over all channel dimensions.
        num_channels = input_img.shape[2]
        output_imgs = []

        for i in range (num_channels):
            channel_img = input_img[:,:,i]
            if op == 'erosion':
                processed_channel = erosion(channel_img, self.filter_kernel)
            elif op == 'dilation':
                processed_channel = dilation(channel_img, self.filter_kernel)
            elif op == 'opening':
                processed_channel = opening(channel_img, self.filter_kernel)
            elif op == 'closing':
                processed_channel = closing(channel_img, self.filter_kernel)
            else:
                raise ValueError('Operation not supported')
            output_imgs.append(processed_channel)

        combined_output_img = np.stack(output_imgs, axis=2)

        return StepResult(combined_output_img)

    def config_schema(self):
        #default wert anpassen für testen und ausarbeitung
        return {
            'type': 'object',
            'properties': {
                'operation': {'type': 'string', 'default': 'dilation'}
            },
            'required': ['operation']
        }