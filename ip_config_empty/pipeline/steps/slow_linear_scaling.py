import numpy as np
from pipeline.steps.step import Step, StepResult


class SlowLinearScalingStep(Step):

    def apply(self, input_img: np.ndarray, config: dict = None) -> StepResult:
        c1 = config.get('c1', 0.0)
        c2 = config.get('c2', 1.0)

        output_img = input_img.copy()

        # Die Farbkanäle extrahieren
        r = output_img[:, :, 0]
        g = output_img[:, :, 1]
        b = output_img[:, :, 2]
        a = None
        if output_img.shape[2] == 4:
            a = output_img[:, :, 3]  # Alpha bleibt unverändert

        # Lineare Transformation mit eigenen Funktionen für jeden Kanal
        r_new = self.add(self.multiply(r, c2), c1)
        g_new = self.add(self.multiply(g, c2), c1)
        b_new = self.add(self.multiply(b, c2), c1)

        # Das transformierte Bild zusammenführen
        output_img[:, :, 0] = r_new
        output_img[:, :, 1] = g_new
        output_img[:, :, 2] = b_new
        if a is not None:
            output_img[:, :, 3] = a  # Alpha-Kanal bleibt unverändert

        return StepResult(output_img)

    def multiply(self, arr, scalar):
        """Elementweise Multiplikation eines Arrays mit einem Skalar."""
        result = np.zeros_like(arr)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                result[i, j] = arr[i, j] * scalar
        return result

    def add(self, arr, scalar):
        """Elementweise Addition eines Arrays mit einem Skalar."""
        result = np.zeros_like(arr)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                result[i, j] = arr[i, j] + scalar
        return result

    def config_schema(self):
        return {
            'type': 'object',
            'properties': {
                'c1': {'type': 'number', 'minimum': -255.0, 'maximum': 255.0, 'default': 0.0},
                'c2': {'type': 'number', 'minimum': -10.0, 'maximum': 10.0, 'default': 1.0},
            }
        }