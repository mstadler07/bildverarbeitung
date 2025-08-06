import numpy as np
from scipy.ndimage import median_filter

from pipeline.steps.step import Step, StepResult


class MedianFilterStep(Step):

    def apply(self, input_img: np.ndarray, config: dict = None) -> StepResult:



        n = config['n']
        m = config['m']


        # Prüfe die Anzahl der Dimensionen des Eingabebildes
        if input_img.ndim == 2:  # Graustufenbild
            # Wende den Medianfilter direkt an
            filtered_img = median_filter(input_img, size=(m, n), mode='constant', cval=0)
            combined_output_img = np.expand_dims(filtered_img,
                                                 axis=2)  # fügt eine Kanal-Achse hinzu, um Konsistenz zu gewährleisten

        elif input_img.ndim == 3:  # Mehrkanaliges Bild
            num_channels = input_img.shape[2]
            output_imgs = []

            # Iteriere über alle Kanäle und wende den Median-Filter an
            for channel in range(num_channels):
                filtered_channel = median_filter(input_img[:, :, channel], size=(m, n), mode='constant', cval=0)
                output_imgs.append(filtered_channel)

            # Kombiniere die gefilterten Kanäle entlang der dritten Achse
            combined_output_img = np.stack(output_imgs, axis=2)

        else:
            raise ValueError("Ungültige Bilddimensionen. Erwartet 2D oder 3D Array.")

        # Rückgabe des Resultats
        return StepResult(combined_output_img)

    def config_schema(self):
        return {'type': 'object',
                'properties': {
                    'n': {'type': 'integer', 'minimum': 3, 'maximum': 7, 'default': 3 },
                    'm': {'type': 'integer', 'minimum': 3, 'maximum': 7, 'default': 3 }
                }
                }