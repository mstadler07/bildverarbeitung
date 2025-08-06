import numpy as np

from typing import List, Tuple

from pipeline.steps.semantic_segmentation import SemanticSegmentationStep
from pipeline.pipeline import Pipeline
from pipeline.steps.add import AddStep
from pipeline.steps.camera import CameraStep
from pipeline.steps.channel_extraction import ChannelExtractionStep
from pipeline.steps.fast_convolution import FastConvStep
from pipeline.steps.difference import DiffStep
from pipeline.steps.fast_linear_scaling import FastLinearScalingStep
from pipeline.steps.load_file import LoadFileStep
from pipeline.steps.set_channel import SetChannelToConstStep
from pipeline.steps.slow_convolution import SlowConvStep
from pipeline.steps.slow_linear_scaling import SlowLinearScalingStep
from pipeline.steps.subtract import SubtractStep
from pipeline.steps.morph_ops import MorphOpStep
from pipeline.steps.median_filter import MedianFilterStep
from pipeline.steps.yolo_object_detection import YoloObjectDetectionStep


def pipeline_simple():
    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Select Channels', ChannelExtractionStep(), {'channels': '0003'})
    ]

    return Pipeline('Simple Pipeline', steps)


def pipeline_camera():
    steps = [
        ('Get Camera Frame', CameraStep(), {}),
        ('Select Channels', ChannelExtractionStep(), {'channels': '0003'})
    ]

    return Pipeline('Camera Pipeline', steps)


def pipeline_yolo():
    steps = [
        ('Get Camera Frame', CameraStep(), {}),
        ('Predict', YoloObjectDetectionStep(), {
            'weights': 'models/yolov10n.pt',
            # Path to the YOLOv8 model weights (can be a pre-trained one like 'yolov8n.pt')
            'imgsz': 320,  # Image size for inference
            'conf': 0.5  # Confidence threshold
        })
    ]

    return Pipeline('Yolo Pipeline', steps)

def pipeline_slow_linear_scaling():
    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Slow Linear Scaling', SlowLinearScalingStep(), {})
    ]

    return Pipeline('Slow Linear Scaling', steps)


def pipeline_fast_linear_scaling():
    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Fast Linear Scaling', FastLinearScalingStep(), {})
    ]

    return Pipeline('Fast Linear Scaling', steps)


def pipeline_compare_fast_slow_scaling():
    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Subtract', DiffStep((FastLinearScalingStep(), SlowLinearScalingStep())), {'minuend': {}, 'subtrahend': {}}),
        ('Set Alpha to 255', SetChannelToConstStep(), {'value': 255, 'channel_index': 3})
    ]

    return Pipeline('Compare Fast/Slow Linear Scaling', steps)


def pipeline_compare_fast_slow_convolution():
    kernel = np.array([[1 / 36, 1 / 36, 1 / 36, -1 / 36, -1 / 36, -1 / 36 ],
                       [1 / 36, 1 / 36, 1 / 36, -1 / 36, -1 / 36, -1 / 36 ],
                       [1 / 36, 1 / 36, 1 / 36, -1 / 36, -1 / 36, -1 / 36 ],
                       [1 / 36, 1 / 36, 1 / 36, -1 / 36, -1 / 36, -1 / 36 ],
                       [1 / 36, 1 / 36, 1 / 36, -1 / 36, -1 / 36, -1 / 36 ],
                       [1 / 36, 1 / 36, 1 / 36, -1 / 36, -1 / 36, -1 / 36 ]])


    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/landscape_small.png'}),
        ('Subtract', DiffStep((FastConvStep(kernel), SlowConvStep(kernel))), {'minuend': {}, 'subtrahend': {}}),
        ('Set Alpha to 255', SetChannelToConstStep(), {'value': 255, 'channel_index': 3})
    ]

    return Pipeline('Compare Fast/Slow Convolution', steps)


def pipeline_slow_convolution():
    kernel = np.array([[1 / 16, 1 / 16, -1 / 16, -1 / 16],
                       [1 / 16, 1 / 16, -1 / 16, -1 / 16],
                       [1 / 16, 1 / 16, -1 / 16, -1 / 16],
                       [1 / 16, 1 / 16, -1 / 16, -1 / 16]])
    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Slow Convolution', SlowConvStep(kernel), {})
    ]

    return Pipeline('Slow Convolution', steps)


def pipeline_fast_convolution():
    kernel = np.array([[1 / 16, 1 / 16, -1 / 16, -1 / 16],
                       [1 / 16, 1 / 16, -1 / 16, -1 / 16],
                       [1 / 16, 1 / 16, -1 / 16, -1 / 16],
                       [1 / 16, 1 / 16, -1 / 16, -1 / 16]])
    #kernel = np.array([[0, 1, 0],
     #                  [1, -4, 1],
      #                 [0, 1, 0]])
    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Fast Convolution', FastConvStep(kernel), {})
    ]

    return Pipeline('Fast Convolution', steps)

def pipeline_unsharp_masking():
    gaussian_filter = np.array([[1, 4, 7, 4, 1],
                                [4, 16 ,22, 16, 4],
                                [7, 26, 41, 26, 7],
                                [4, 16 ,22, 16, 4],
                                [1, 4, 7, 4, 1]], dtype=np.float32)
    gaussian_filter /= np.sum(gaussian_filter)
    steps = [
        ('Load Original', LoadFileStep(), {'file': 'img/sieb.jpg'}),
        ('Fast Convolution', FastConvStep(gaussian_filter), {}),
        ('Subtract', SubtractStep(LoadFileStep()), {'step': {'file': 'img/sieb.jpg'}, 'input from step': True}),
        ('Add', AddStep(LoadFileStep()), {'step': {'file': 'img/sieb.jpg'}})
    ]

    return Pipeline('Unsharp Masking', steps)

def pipeline_morph():
    kernel1 = np.array([[0, 1, 0],
                       [1, 1, 1],
                       [0, 1, 0]])
    kernel2 = np.ones((3, 3))  # Ein 3x3-Quadrat
    kernel3 = np.array([[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                        [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                        [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]])  # Diagonale Struktur

    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Morph', MorphOpStep(kernel3), {})
    ]

    return Pipeline('Morph Filter', steps)

def pipeline_median():
    steps = [
        ('Load File', LoadFileStep(), {'file': 'img/512.png'}),
        ('Median', MedianFilterStep(), {'n': 3, 'm': 3})
    ]

    return Pipeline('Median Filter', steps)

def pipeline_load_file_segmentation():
    steps = [
        ('Load File', LoadFileStep(), {'file': 'ip_config_empty/img/512x512.png'}),
        ('Semantic Segmentation', SemanticSegmentationStep(), {'model': 'fcn'})
    ]
    return Pipeline('Load File Segmentation Pipeline', steps)

def pipeline_camera_segmentation():
    steps = [
        ('Get Camera Frame', CameraStep(), {}),
        ('Semantic Segmentation', SemanticSegmentationStep(), {'model': 'deeplab'})
    ]
    return Pipeline('Camera Segmentation Pipeline', steps)


defined_pipelines: List[Tuple[str, Pipeline]] = [
    pipeline_camera(),
    pipeline_yolo(),
    pipeline_simple(),
    pipeline_slow_convolution(),
    pipeline_fast_convolution(),
    pipeline_slow_linear_scaling(),
    pipeline_fast_linear_scaling(),
    pipeline_compare_fast_slow_scaling(),
    pipeline_compare_fast_slow_convolution(),
    pipeline_unsharp_masking(),
    pipeline_morph(),
    pipeline_median(),
    pipeline_load_file_segmentation(),
    pipeline_camera_segmentation(),
]