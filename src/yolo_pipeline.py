# %% Imports

import torch
from IPython.display import Image  # for displaying images
import os 
import random
import shutil
from sklearn.model_selection import train_test_split
import xml.etree.ElementTree as ET
from xml.dom import minidom
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import matplotlib.pyplot as plt

random.seed(108)

# %% Main Directories

"""
    /!\ Tous les dossiers et/ou sous-dossiers doivent être créés en amont pour
        que tout fonctionne. Il peut y avoir une erreur si un ou des sous-
        dossier(s) ne sont pas créés. /!\
"""

workingDir = 'D:/UTC/Cours/P22/SY32/projet/test yolo' # => YOLOv5 directory
dataSetDir = 'D:/UTC/Cours/P22/SY32/projet/n2/dataset-main'

# %% Function to get the data from XML Annotation

""" 
    On commence par créer une fonction pour extraire les informaations sur les
    annotations depuis les fichiers XML car tout n'était pas disponible dans
    les CSV en particulier les tailles des imges nécessaire pour les
    annotations de YOLOv5
"""

def extract_info_from_xml(xml_file):
    root = ET.parse(xml_file).getroot()
    
    # Initialise the info dict 
    info_dict = {}
    info_dict['bboxes'] = []

    # Parse the XML Tree
    for elem in root:
        # Get the file name 
        if elem.tag == "filename":
            info_dict['filename'] = elem.text
            
        # Get the image size
        elif elem.tag == "size":
            image_size = []
            for subelem in elem:
                image_size.append(int(subelem.text))
            
            info_dict['image_size'] = tuple(image_size)
        
        # Get details of the bounding box 
        elif elem.tag == "object":
            bbox = {}
            for subelem in elem:
                if subelem.tag == "name":
                    bbox["class"] = subelem.text
                    
                elif subelem.tag == "bndbox":
                    for subsubelem in subelem:
                        bbox[subsubelem.tag] = int(subsubelem.text)            
            info_dict['bboxes'].append(bbox)
    
    return info_dict

# print(extract_info_from_xml(dataSetDir + '/train/labels/amagnero_pos_001.xml'))

# %% Save to yolov5 format

"""
    On crée ensuite une fonction pour transformer les annotations en PascalVOC
    vers le format de YOLO qui utilise une échelle 1 sur les axes x et y et qui
    prend le centre de l'annotation comme point de repère. Cette fonction
    permet aussi de sauvegarder la conversion dans un fichier .txt
"""

# Dictionary that maps class names to IDs
class_name_to_id_mapping = {"ecocup": 0}

# Convert the info dict to the required yolo format and write it to disk
def convert_to_yolov5(info_dict):
    print_buffer = []
    
    # For each bounding box
    for b in info_dict["bboxes"]:
        try:
            class_id = class_name_to_id_mapping[b["class"]]
        except KeyError:
            print("Invalid Class. Must be one from ", class_name_to_id_mapping.keys())
        
        # Transform the bbox co-ordinates as per the format required by YOLO v5
        b_center_x = (b["xmin"] + b["xmax"]) / 2 
        b_center_y = (b["ymin"] + b["ymax"]) / 2
        b_width    = (b["xmax"] - b["xmin"])
        b_height   = (b["ymax"] - b["ymin"])
        
        # Normalise the co-ordinates by the dimensions of the image
        image_w, image_h, image_c = info_dict["image_size"]  
        b_center_x /= image_w 
        b_center_y /= image_h 
        b_width    /= image_w 
        b_height   /= image_h 
        
        #Write the bbox details to the file 
        print_buffer.append("{} {:.3f} {:.3f} {:.3f} {:.3f}".format(class_id, b_center_x, b_center_y, b_width, b_height))
        
    # Name of the file which we have to save 
    save_file_name = workingDir + "/labels_txt/" + info_dict["filename"].replace("jpg", "txt")
    
    # Save the annotation to disk
    print("\n".join(print_buffer), file= open(save_file_name, "w"))

# %% Convert the anotations

"""
    On utilise les 2 fonctions précédentes pour transformer toutes les
    annotations au format YOLOv5
"""

# Get the annotations
annotations = [x for x in os.listdir(dataSetDir + '/train/labels/') if x[-3:] == "xml"]
annotations.sort()

# Convert and save the annotations
for ann in tqdm(annotations):
    info_dict = extract_info_from_xml(dataSetDir + '/train/labels/' + ann)
    convert_to_yolov5(info_dict)
annotations = [x for x in os.listdir(workingDir + "/labels_txt/") if x[-3:] == "txt"]

# %% Test annotaion

"""
    On teste les annotations pour vérifier que l'on a pas de soucis de
    conversion PascalVoc vers YOLOv5
"""

random.seed(78)

class_id_to_name_mapping = dict(zip(class_name_to_id_mapping.values(), class_name_to_id_mapping.keys()))

def plot_bounding_box(image, annotation_list):
    annotations = np.array(annotation_list)
    w, h = image.size
    
    plotted_image = ImageDraw.Draw(image)

    transformed_annotations = np.copy(annotations)
    transformed_annotations[:,[1,3]] = annotations[:,[1,3]] * w
    transformed_annotations[:,[2,4]] = annotations[:,[2,4]] * h 
    
    transformed_annotations[:,1] = transformed_annotations[:,1] - (transformed_annotations[:,3] / 2)
    transformed_annotations[:,2] = transformed_annotations[:,2] - (transformed_annotations[:,4] / 2)
    transformed_annotations[:,3] = transformed_annotations[:,1] + transformed_annotations[:,3]
    transformed_annotations[:,4] = transformed_annotations[:,2] + transformed_annotations[:,4]
    
    for ann in transformed_annotations:
        obj_cls, x0, y0, x1, y1 = ann
        plotted_image.rectangle(((x0,y0), (x1,y1)))
        
        plotted_image.text((x0, y0 - 10), class_id_to_name_mapping[(int(obj_cls))])
    
    plt.imshow(np.array(image))
    plt.show()

# Get any random annotation file 
annotation_file =  random.choice(annotations)
with open(workingDir + "/labels_txt/" + annotation_file, "r") as file:
    annotation_list = file.read().split("\n")[:-1]
    annotation_list = [x.split(" ") for x in annotation_list]
    annotation_list = [[float(y) for y in x ] for x in annotation_list]

#Get the corresponding image file
image_file = dataSetDir + "/train/images/pos/" + annotation_file.replace("txt", "jpg")
assert os.path.exists(image_file)

#Load the image
image = ImageOps.exif_transpose(Image.open(image_file))

#Plot the Bounding Box
plot_bounding_box(image, annotation_list)

# %% Set up data

"""
    On charge toutes les données d'entrainement en mémoire (la liste des images
    et les annotations), on les trie dans l'ordre alphabétique pour que l'on
    ait toujours les mêmes résultats et on sépare le jeu de données en
    Entrainement/Validation/Test.
"""

# Read images and annotations
images = [x for x in os.listdir(dataSetDir + "/train/images/pos/") if x[-3:] == "jpg"]
annotations = [x for x in os.listdir(workingDir + "/labels_txt/") if x[-3:] == "txt"]

images.sort()
annotations.sort()

# Split the dataset into train-valid-test splits 
train_images, val_images, train_annotations, val_annotations = train_test_split(images, annotations, test_size = 0.2, random_state = 1)
val_images, test_images, val_annotations, test_annotations = train_test_split(val_images, val_annotations, test_size = 0.5, random_state = 1)

# %% Test

"""
    On vérifie qu'aucune image n'a d'annotations manquante. Si c'est le cas, on
    supprime simplement ces images.
"""

for j in images:
    if not j.replace('jpg','txt') in annotations:
        print (j)

# %% Move data to folders

"""
    On déplace les données d'entrainement/de validation/de test dans des
    dossiers spécifiques car YOLOv5 fonctionne ainsi.
"""

#Utility function to move images 
def move_files_to_folder(start_path, list_of_files, destination_folder):
    for f in list_of_files:
        try:
            shutil.copy(start_path + f, destination_folder)
        except:
            print(f)
            assert False

# Move the splits into their folders
move_files_to_folder(dataSetDir + "/train/images/pos/", train_images, workingDir + '/images/train')
move_files_to_folder(dataSetDir + "/train/images/pos/", val_images, workingDir + '/images/val/')
move_files_to_folder(dataSetDir + "/train/images/pos/", test_images, workingDir + '/images/test/')
move_files_to_folder(workingDir + "/labels_txt/", train_annotations, workingDir + '/annotations/train/')
move_files_to_folder(workingDir + "/labels_txt/", val_annotations, workingDir + '/annotations/val/')
move_files_to_folder(workingDir + "/labels_txt/", test_annotations, workingDir + '/annotations/test/')

# %% Launch YOLO training

"""
    We now have to launch YOLOv5 training. To do this we need to be in a
    dedicated console, located in the YOLOv5 folder and launch the following
    commands :
        - pip install -r requirements.txt
            => going to install required deps
        - python train.py --img 640 --cfg yolov5x.yaml --batch 16
          --epochs 100 --data ecocup.yaml --weights yolov5x.pt
          --name ecocup_test_v5x100 --device 0
            => will launch the training with 100 epochs, a batch of 16, with
               pre trained weights of yolov5x and with the GPU 0 (change 0 to 
               'cpu' if you do not have a GPU or a not CUDA compatible one).
    Il faut en moyenne 2h15 pour faire 100 epochs sur Google Colab !
"""

# %% Launch YOLO detect

"""
    We now have to detect our ecocups in the test images of the data-set. To do
    this we need to be in a dedicated console, located in the YOLOv5 folder and
    launch the following commands :
        - python detect.py --source
          <test data set directory> --weight
          runs/train/<name of the train (previous step)>/weights/best.pt
          --conf 0.1 --name test_detect_100 --device 0 --save-txt --save-conf
              => will launch the detection of the test data-set with the
              previously trained YOLO model and a 0.1 parameter of confidence.
              Change device to 'cpu' if you do not have one or a CUDA
              compatible one.
    On attend en moyenne 2 min pour tout détecter !
"""
    
# %% Convert YOLO annotaions to COCO to SY32

"""
    On convertit enfin les résultats de la détection du format YOLO au
    format COCO puis au format SY32 !
"""

import pybboxes as pbx

runDir = "D:/UTC/Cours/P22/SY32/projet/test yolo/yolov5/runs/detect/test_detect35"

# 100 epochs
test_img = [[x,runDir + "/labels/"+x] for x in os.listdir(runDir + "/labels/") if x[-3:] == "txt"]
save_csv = runDir + "/csv_annotations.csv"


csv_file= open(save_csv, "w")


for img in test_img:
    annotations_file = open(img[1],'r')
    imgOpn = Image.open(dataSetDir + "/test/" + img[0].replace('txt','jpg'))
    imgH, imgW = imgOpn.size
    for line in annotations_file.readlines():
        cellType, cellX, cellY, cellW, cellH, cellP = line.split(' ')
        cellX = float(cellX)
        cellY = float(cellY)
        cellH = float(cellH)
        cellW = float(cellW)
        cellP = float(cellP)
        yolo_box = (cellX,cellY,cellW,cellH)
        coco_box = pbx.convert_bbox(yolo_box, from_type="yolo", to_type="coco", image_size = imgOpn.size)
        print("{}, {}, {}, {}, {}, {}".format(img[0].replace('txt','jpg'),coco_box[1],coco_box[0],coco_box[3],coco_box[2],cellP),file=csv_file)



csv_file.close()

# %% Final STEP

"""
    On envoie le fichier des annotations au format CSV précédemment créé sur le
    site de l'UV et on prie pour avoir un bon résultat de détection !
"""
