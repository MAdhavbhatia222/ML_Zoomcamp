#!/usr/bin/env python
# coding: utf-8

import tflite_runtime.interpreter as tflite
import numpy as np
interpreter = tflite.Interpreter(model_path='bees-wasps-v2.tflite')
interpreter.allocate_tensors()

input_index = interpreter.get_input_details()[0]['index']
output_index = interpreter.get_output_details()[0]['index']


classes = [
    'prediction'
]

from io import BytesIO
from urllib import request
from urllib.parse import urlparse

from PIL import Image

def download_image(url):
    if urlparse(url).scheme not in ('http', 'https'):
        raise ValueError('Only http and https URLs are supported')
    with request.urlopen(url, timeout=15) as resp:
        buffer = resp.read()
    stream = BytesIO(buffer)
    img = Image.open(stream)
    return img


def prepare_image(img, target_size):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size, getattr(Image, 'Resampling', Image).NEAREST)
    return img

# url = 'http://bit.ly/mlbookcamp-pants'

def preprocess_input(x):
    return x /255.0

def predict(url):
    img = download_image(url)
    img = prepare_image(img,(150, 150))

    x = np.array(img, dtype='float32')
    X = np.array([x])
    X = preprocess_input(X)
    
    interpreter.set_tensor(input_index, X)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_index)

    float_predictions = preds[0].tolist()

    return dict(zip(classes, float_predictions))


def lambda_handler(event, context):
    url = event['url']
    result = predict(url)
    return result