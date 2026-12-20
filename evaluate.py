"""Evaluate the saved TensorFlow Lite models on the validation split.

Usage (from the repository root):
    pip install -r requirements.txt
    python evaluate.py                # all models
    python evaluate.py mobilenet dnn  # selected models

The split matches the notebooks: Keras' validation_split=0.2 takes the first
20% of each class, sorted by file name. Because the dataset contains copies and
augmented versions of the same photos, accuracy is also reported without the
validation images that closely match a training image.
"""
import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'Dataset' / 'MaizeDiseaseImage_Classification_Dataset_Ghana'
CLASSES = ['Blight', 'Common_rust', 'Gray_leaf_spot', 'Healthy', 'Streak_virus']
EXTENSIONS = {'.jpg', '.jpeg', '.png'}
NEAR_COPY = 0.95  # correlation between 24x24 greyscale thumbnails


def load(path):
    """Return the model input and a small greyscale thumbnail."""
    with Image.open(path) as image:
        rgb = image.convert('RGB').resize((96, 96), Image.NEAREST)
        grey = image.convert('L').resize((24, 24), Image.BILINEAR)
    return np.asarray(rgb, np.float32) / 255, np.asarray(grey, np.float32)


def normalise(thumbnails):
    flat = thumbnails.reshape(len(thumbnails), -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)


def has_near_copy(validation, training):
    """Compare each validation image with training, in all 8 orientations."""
    training = normalise(training)
    best = np.zeros(len(validation))
    for turns in range(4):
        rotated = np.rot90(validation, turns, axes=(1, 2))
        for view in (rotated, rotated[:, :, ::-1]):
            best = np.maximum(best, (normalise(view) @ training.T).max(axis=1))
    return best > NEAR_COPY


def load_validation():
    images, labels, copies = [], [], []
    for label, name in enumerate(CLASSES):
        folder = DATASET / name
        files = sorted(p for p in folder.glob('*')
                       if p.suffix.lower() in EXTENSIONS)
        if not files:
            print(f'Skipping {name}: no images found in {folder}')
            continue
        count = int(0.2 * len(files))
        loaded = [load(p) for p in files]
        thumbnails = np.stack([thumb for _, thumb in loaded])
        images += [rgb for rgb, _ in loaded[:count]]
        labels += [label] * count
        copies.append(has_near_copy(thumbnails[:count], thumbnails[count:]))
    if not images:
        sys.exit('No images found.')
    return np.stack(images), np.array(labels), np.concatenate(copies)


def predict(model_path, images):
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]['index']
    output_index = interpreter.get_output_details()[0]['index']
    predictions = []
    for image in images:
        interpreter.set_tensor(input_index, image[None])
        interpreter.invoke()
        predictions.append(interpreter.get_tensor(output_index)[0].argmax())
    return np.array(predictions)


def main():
    wanted = sys.argv[1:]
    images, labels, copies = load_validation()
    print(f'{len(labels)} validation images, '
          f'{copies.sum()} with a near copy in training\n')
    print(f'{"Model":<14}{"All":>8}{"No copies":>11}{"Size (KB)":>11}')
    for path in sorted((ROOT / 'models').glob('*/*.tflite')):
        name = path.parent.name
        if wanted and name not in wanted:
            continue
        correct = predict(path, images) == labels
        print(f'{name:<14}{correct.mean():>8.1%}{correct[~copies].mean():>11.1%}'
              f'{path.stat().st_size / 1024:>11,.0f}')
        for label in np.unique(labels):
            kept = (labels == label) & ~copies
            print(f'    {CLASSES[label]:<16} without copies: '
                  f'{correct[kept].sum()}/{kept.sum()}')


if __name__ == '__main__':
    main()
