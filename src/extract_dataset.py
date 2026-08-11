# -*- coding: utf-8 -*-
"""
Created on Fri May 27 20:08:40 2022

@author: adrien
"""

# %% lib imports

import numpy as np
import matplotlib.pyplot as plt
from skimage import io
import os
from skimage.color import rgb2gray
import csv
import pandas as pd
from PIL import Image


# %% img loading


baseDir = './dataset-main/train/images/'

raw_img_neg = {}
raw_img_pos = {}

filesPos = os.listdir('./dataset-main/train/images/pos/')
filesNeg = os.listdir('./dataset-main/train/images/neg/')

i = 0
j = 0
print('Saving positive images')
for fp in filesPos:
    raw_img_pos[fp[:-4:]] = (rgb2gray(io.imread(baseDir + 'pos/' + fp))*255).astype('uint8')
    i+=1
    print(i)
print('End')
print('Saving negative images')
for fn in filesNeg:
    raw_img_neg[fn[:-4:]] = (rgb2gray(io.imread(baseDir + 'neg/' + fn))*255).astype('uint8')
    j+=1
    print(j)
print('End')
# %% csv loading + ecocup extraction

csvFiles = os.listdir('./dataset-main/train/labels_csv/')
csvImg = {}

for fp in csvFiles:
    key = fp[:-4:]
    csvImg[key] = {}
    
    localCsv = pd.read_csv('./dataset-main/train/labels_csv/' + fp, delimiter=' ', header=None).values.tolist()
    
    localLabels = []
    localImgs = []
    
    for local in localCsv:
        localLabels.append(list(map(int,local[0].split(','))))
        
    for label in localLabels:
        localImgs.append(raw_img_pos[key][label[0]:label[0]+label[2],label[1]:label[1]+label[3]])
        
    csvImg[key]['labels'] = localLabels
    csvImg[key]['imgs'] = localImgs
    if len(localLabels)> 1:
        print(key, localLabels)

# %% Extract ecocups from img

for key in csvImg:
    imgs = csvImg[key]['imgs']
    i=1
    for img in imgs:
        localImg = Image.fromarray(img)
        localImg.save('./dataset-main/train/extracted/' + key + '_%02d.jpg' %i)
        i+=1

# %% Create negatives img for train


    