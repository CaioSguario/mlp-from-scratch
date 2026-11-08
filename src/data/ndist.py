import os
import numpy as np
from PIL import Image

def load_nist_dataset(base_dir="../dataset", max_samples_per_class=300):
    X = []
    y = []
    
    digit_classes = [format(i, 'x') for i in range(48, 58)]
    letter_classes = [format(i, 'x') for i in range(65, 91)]

    classes = digit_classes + letter_classes
    class_mapping = {c: idx for idx, c in enumerate(classes)}
    
    print("Carregando imagens do dataset NIST SD19 local...")
    for folder_name in os.listdir(base_dir):
        if folder_name in class_mapping:
            class_idx = class_mapping[folder_name]
            folder_path = os.path.join(base_dir, folder_name)
            
            count = 0
            # Varre as subpastas (ex: hsf_0, hsf_1, etc.)
            for root, _, files in os.walk(folder_path):
                for file in files:
                    if file.endswith(('.png', '.jpg', '.jpeg')): # Caso tenha convertido os binários para PNG
                        img_path = os.path.join(root, file)
                        try:
                            img = Image.open(img_path).convert('L') # Escala de cinza
                            img = img.resize((28, 28)) # Padroniza para 28x28
                            img_array = np.array(img, dtype=np.float32) / 255.0
                            
                            X.append(img_array.flatten())
                            y.append(class_idx)
                            
                            count += 1
                            if count >= max_samples_per_class:
                                break
                        except Exception as e:
                            pass
                if count >= max_samples_per_class:
                    break
                        
    X = np.array(X)
    y_raw = np.array(y)
    
    # One-Hot Encoding para as 10 classes
    num_samples = len(y_raw)
    y_onehot = np.zeros((num_samples, len(classes)))

    y_onehot[np.arange(num_samples), y_raw] = 1.0
    
    return X, y_onehot
