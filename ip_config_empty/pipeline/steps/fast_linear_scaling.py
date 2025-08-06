import numpy as np

from pipeline.steps.step import Step, StepResult


class FastLinearScalingStep(Step):

    def apply(self, input_img: np.ndarray, config: dict = None) -> StepResult:
        c1 = config['c1']
        c2 = config['c2']

        output_img = input_img.copy()
        print(input_img.shape)

        # Die Farbkanäle extrahieren
        rgb = output_img[:, :, :3]
        if output_img.shape[2] == 4:
            a = output_img[:, :, 3]  # Der Alpha-Kanal bleibt unverändert

        # Broadcasting für die lineare Transformation: c2 * rgb + c1 * c2
        rgb_new = c2 * rgb + c1 * c2

        if output_img.shape[2] == 4:
            output_img[:, :, :3] = rgb_new
            output_img[:, :, 3] = a
        else:
            output_img = rgb_new
        print(output_img.shape)
        return StepResult(output_img)

    def config_schema(self):
        return {
            'type': 'object',
            'properties': {

                'c1': {'type': 'number', 'minimum': -255.0, 'maximum': 255.0, 'default': 0.0},
                'c2': {'type': 'number', 'minimum': -10.0, 'maximum': 10.0, 'default': 1.0},

            }
        }