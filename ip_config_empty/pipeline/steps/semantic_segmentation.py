import torch
import numpy as np
from torchvision import transforms, models
from torchvision.models.segmentation import FCN_ResNet101_Weights, DeepLabV3_ResNet101_Weights

from pipeline.steps.step import Step, StepResult


class SemanticSegmentationStep(Step):
    def __init__(self):
        self.models = {}

    def load_model(self, model_name):
        # Load the appropriate model based on model_name
        if model_name == 'fcn':
            model = models.segmentation.fcn_resnet101(weights=FCN_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1)
        elif model_name == 'deeplab':
            model = models.segmentation.deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1)
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        # Set the model to evaluation mode
        model.eval()

        # Add the model to self.models dictionary
        self.models[model_name] = model
        return model

    def apply(self, input_img: np.ndarray, config: dict = None) -> StepResult:

        model_name = config['model'].lower()

        model = self.models.get(model_name) or self.load_model(model_name)

        # Konvertiere input_img zu einem RGB-Bild im Typ uint8
        input_img_rgb = input_img[:, :, :3].astype(np.uint8)

        # Umwandlung des Eingabebildes in einen PyTorch-Tensor
        transform = transforms.ToTensor()
        input_tensor = transform(input_img_rgb).unsqueeze(0)  # Batch-Dimension hinzufügen

        # Sicherstellen, dass das Modell im Evaluationsmodus ist
        model.eval()

        # Perform the segmentation.
        with torch.no_grad():
            output = model(input_tensor)['out'][0]

        # Convert output to a segmentation mask.
        seg_mask = output.argmax(0).byte().cpu().numpy()

        # Map the segmentation mask to colors.
        seg_mask_color = self.visualize_segmentation_mask(seg_mask)

        # Return the color segmentation mask as the output.
        return StepResult(seg_mask_color)

    def visualize_segmentation_mask(self, seg_mask: np.ndarray):

        # Definiere Farben für die Klassen 0 bis 20 (z.B. VOC-Klassen)
        # Klassenfarben: 0 = Schwarz, 1 = Blau, 2 = Grün, etc.
        class_colors = {
            0: [0, 0, 0],  # Hintergrund - Schwarz
            1: [128, 0, 0],  # Klasse 1 - Dunkelrot - Aeroplane
            2: [0, 128, 0],  # Klasse 2 - Dunkelgrün - Bicycle
            3: [128, 128, 0],  # Klasse 3 - Oliv - Bird
            4: [0, 0, 128],  # Klasse 4 - Dunkelblau - Boat
            5: [128, 0, 128],  # Klasse 5 - Violett - Bottle
            6: [0, 128, 128],  # Klasse 6 - Türkis - Bus
            7: [128, 128, 128],  # Klasse 7 - Grau - Car
            8: [64, 0, 0],  # Klasse 8 - Dunkelrot (leicht) - Cat
            9: [192, 0, 0],  # Klasse 9 - Rot - Chair
            10: [64, 128, 0],  # Klasse 10 - Grün - Cow
            11: [192, 128, 0],  # Klasse 11 - Orange - Diningtable
            12: [64, 0, 128],  # Klasse 12 - Dunkelviolett - Dog
            13: [192, 0, 128],  # Klasse 13 - Pink - Horse
            14: [64, 128, 128],  # Klasse 14 - Hellblau - Motorbike
            15: [192, 128, 128],  # Klasse 15 - Rosa - Person
            16: [0, 64, 0],  # Klasse 16 - Dunkelgrün (leicht) - Potted plant
            17: [128, 64, 0],  # Klasse 17 - Braun - Sheep
            18: [0, 192, 0],  # Klasse 18 - Hellgrün - Sofa
            19: [128, 192, 0],  # Klasse 19 - Helloliv - Train
            20: [0, 64, 128]  # Klasse 20 - Dunkelblau (leicht) - TV/Monitor
        }

        color_mask = np.zeros((seg_mask.shape[0], seg_mask.shape[1], 3), dtype=np.uint8)

        for class_id, color in class_colors.items():
            color_mask[seg_mask == class_id] = color

        return color_mask

    def config_schema(self):
        return {
            'type': 'object',
            'properties': {
                'model': {'type': 'string', 'default': 'fcn'}
            },
            'required': ['model']
        }