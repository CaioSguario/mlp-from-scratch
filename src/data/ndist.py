import os
import random
from collections import defaultdict

import numpy as np

if __package__ and "." in __package__:
    from ..Tensor import Tensor
else:
    from Tensor import Tensor


def as_batch(value):
    """Add a leading batch dimension to a single sample."""
    if not isinstance(value, Tensor):
        return Tensor(np.atleast_2d(value))
    return value if len(value.shape) >= 2 else value.reshape((1, -1))


def one_hot(indices, num_classes):
    indices = np.asarray(indices, dtype=np.intp)
    values = np.zeros((len(indices), num_classes), dtype=np.float32)
    values[np.arange(len(indices)), indices] = 1
    return Tensor(values)


class Dataset:
    def __init__(self, inputs: Tensor, labels: Tensor):
        if inputs.shape[0] != labels.shape[0]:
            raise ValueError("Inputs and labels must have the same number of rows.")
        self.inputs = inputs
        self.labels = labels

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, index):
        """Select matching inputs and labels as independent tensors."""
        inputs = self.inputs.data[index]
        labels = self.labels.data[index]
        return Tensor(inputs, dtype=inputs.dtype), Tensor(labels, dtype=labels.dtype)

    def batches(self, batch_size):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        order = np.random.permutation(len(self))
        for start in range(0, len(self), batch_size):
            yield self[order[start:start + batch_size]]


def load_nist_dataset(base_dir="../dataset", max_samples_per_class=300, *, unique_images=False):
    from PIL import Image

    seen = set()
    X = []
    y = []
    
    digit_classes = [format(i, 'x') for i in range(48, 58)]
    letter_classes = [format(i, 'x') for i in range(65, 91)]

    classes = digit_classes + letter_classes
    class_mapping = {c: idx for idx, c in enumerate(classes)}
    
    print("Carregando imagens do dataset NIST SD19 local...")
    for folder_name in sorted(os.listdir(base_dir)):
        if folder_name in class_mapping:
            class_idx = class_mapping[folder_name]
            folder_path = os.path.join(base_dir, folder_name)
            
            count = 0
            # Varre as subpastas (ex: hsf_0, hsf_1, etc.)
            for root, dirs, files in os.walk(folder_path):
                dirs.sort()
                for file in sorted(files):
                    if file.endswith(('.png', '.jpg', '.jpeg')): # Caso tenha convertido os binários para PNG
                        img_path = os.path.join(root, file)
                        try:
                            with Image.open(img_path) as image:
                                pixels = image.convert("L").resize((28, 28)).tobytes()
                            if unique_images:
                                if pixels in seen:
                                    continue
                                seen.add(pixels)
                            X.append(bytearray(pixels))
                            y.append(class_idx)
                            
                            count += 1
                            if count >= max_samples_per_class:
                                break
                        except (OSError, ValueError):
                            continue
                if count >= max_samples_per_class:
                    break
                        
    if not X:
        return Tensor.zeros((0, 28 * 28)), Tensor.zeros((0, len(classes)))

    return Tensor(X) * (1.0 / 255.0), one_hot(y, len(classes))

def load_nist_splits(base_dir="../dataset", max_samples_per_class=300, seed=42):
    """Split distinct 28x28 images by class, targeting 70/15/15 percent."""
    X, y = load_nist_dataset(base_dir, max_samples_per_class, unique_images=True)
    by_class = defaultdict(list)
    for index, label in enumerate(y.argmax(axis=1).data.tolist()):
        by_class[label].append(index)

    rng = random.Random(seed)
    train, validation, test = [], [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        n = len(indices)
        if n < 3:
            train.append(indices[0])
            if n == 2:
                smaller = validation if len(validation) <= len(test) else test
                smaller.append(indices[1])
            continue

        held_out = max(1, round(0.15 * n))
        validation.extend(indices[:held_out])
        test.extend(indices[held_out:2 * held_out])
        train.extend(indices[2 * held_out:])

    if not train or not validation or not test:
        raise ValueError("Imagens distintas insuficientes para formar treino, validação e teste.")
    for indices in (train, validation, test):
        rng.shuffle(indices)
    dataset = Dataset(X, y)
    return dataset[train], dataset[validation], dataset[test]
