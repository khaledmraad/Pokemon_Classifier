import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
# switched to PyTorch instead of TensorFlow/Keras
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image
from os import listdir
from os.path import isfile, join
import random
import shutil


class DataSetup:
    def __init__(self,path):
        self.path = path
        self.dirs=os.listdir(self.path)

    def files_info_extractor(self):
        dir_list = os.listdir(self.path)
        X = []
        for i in range(len(dir_list)):
            files = os.listdir(os.path.join(self.path,dir_list[i]))
            for j in range(len(files)):
                X.append([files[j],dir_list[i]])
        return X

    def create_train_val_test_folder(self):
        os.system("rm -rf data_split")
        os.system("mkdir -p data_split/train")
        os.system("mkdir -p data_split/test")
        os.system("mkdir -p data_split/val")
    def clean_images(self):
        os.system("rm -r data_split/train/* data_split/test/* data_split/val/*")
        os.system("find data_split/train/ -name '*.*' -type f -delete")
        os.system("find data_split/val/ -name '*.*' -type f -delete")
        os.system("find data_split/test/ -name '*.*' -type f -delete")

    def data_extractor(self,train_pct, val_pct, test_pct):
        if train_pct+ val_pct+ test_pct!= 1:
            print("Error: train_pct, val_pct and test_pct should sum to 1.")
            return
        sub_classes = random.sample(self.dirs, int(len(self.dirs)))

        for cla in sub_classes:
            os.system('mkdir "data_split/train/' + cla + '"')
            os.system('mkdir "data_split/test/' + cla + '"')
            os.system('mkdir "data_split/val/' + cla + '"')
            os.system("find data_split/train/" + cla + " -name '*.*' -type f -delete")
            os.system("find data_split/val/" + cla + " -name '*.*' -type f -delete")
            os.system("find data_split/test/" + cla + " -name '*.*' -type f -delete")

            temp_files = os.listdir(os.path.join(self.path, cla))

            files = [f for f in temp_files if isfile(os.path.join(self.path, cla, f))]

            train_files = random.sample(files, int(len(files) * (train_pct + val_pct + test_pct)))
            val_files = random.sample(train_files, int(len(files) * (val_pct + test_pct)))
            test_files = random.sample(val_files, int(len(files) * test_pct))
            train_files = [x for x in train_files if x not in val_files]
            val_files = [x for x in val_files if x not in test_files]

            for file in train_files:
                shutil.copy(os.path.join(self.path, cla, file), os.path.join('data_split', 'train', cla, file))
            for file in val_files:
                shutil.copy(os.path.join(self.path, cla, file), os.path.join('data_split', 'val', cla, file))
            for file in test_files:
                shutil.copy(os.path.join(self.path, cla, file), os.path.join('data_split', 'test', cla, file))


    def create_dataloaders(self,batch_size=10, num_workers=4, image_shape=(224, 224)):
        # train augmentations - less aggressive to improve training stability
        train_transforms = transforms.Compose([
            transforms.Resize(image_shape),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), shear=5, scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            # Normalize with ImageNet stats
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        test_transforms = transforms.Compose([
            transforms.Resize(image_shape),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        train_dataset = datasets.ImageFolder('data_split/train/', transform=train_transforms)
        test_dataset = datasets.ImageFolder('data_split/test/', transform=test_transforms)
        val_dataset = datasets.ImageFolder('data_split/val/', transform=test_transforms)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        return train_loader, test_loader, val_loader, train_dataset.classes
