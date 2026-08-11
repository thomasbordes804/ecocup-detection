#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
#Import scikit-learn metrics module for accuracy calculation
from sklearn import metrics
from skimage import io , util
from skimage.io import imread
from skimage.io import imread_collection
import random 
from random import randrange
import matplotlib.pyplot as plt


# In[2]:


################---DEFINITION-DES-VARIABLES---#############

#Taille de la fenêtre de recherche
K = 300
#Taille du re-scaling 
scaling = 64
#Pas de déplacement de la fenêtre
pas_x = 1
pas_y = 1


# In[3]:


def scale(im, nR, nC):
    number_rows = len(im)     # source number of rows 
    number_columns = len(im[0])  # source number of columns 
    return [[ im[int(number_rows * r / nR)][int(number_columns * c / nC)]  
                 for c in range(nC)] for r in range(nR)]


# In[4]:


#################################################################
############--RECUPERATION DES IMAGES POSITIVES D'ECOCUP--#######
#################################################################

X_train_pos = []


#Récupère l'ensemble des chemins des images dans le dossier
dirName = ('C:/Users/thoma/Desktop/GI04/SY32/projet2/train/images-pos/*.jpg')
collection = imread_collection(dirName)

#Récupère l'ensemble des exemples positifs d'écocup
for i in range(1,len(collection)):
    path = collection.files[0]
    path.replace("\\", "/")
    I = io.imread(path)
    #redimension en K//2xK//2
    I = scale(I, scaling, scaling)
    I = util.img_as_float(I)
    I = I.flatten()
    
    X_train_pos.append(I)


# In[5]:


#################################################################
############--RECUPERATION DES IMAGES NEGATIVES D'ECOCUP--#######
#################################################################

X_train_neg = []


#Récupère l'ensemble des chemins des images dans le dossier
dirName = ('C:/Users/thoma/Desktop/GI04/SY32/projet2/train/images-neg/*.jpg')
collection = imread_collection(dirName)

#Récupère l'ensemble des exemples positifs d'écocup
for i in range(1,2000):
    path = collection.files[0]
    path.replace("\\", "/")
    I = io.imread(path)
    #redimension en K//2xK//2
    I = scale(I, scaling, scaling)
    I = util.img_as_float(I)
    I = I.flatten()
    
    X_train_neg.append(I)


# In[180]:


#Definition de base sans l'ajout de pas
def fenetre_glissante(Img, K):
    h, w = Img.shape
    F_G = []
    for y in range(K, h-K): 
        for x in range(K, w-K):
            fenetre = Img[y-K//2:y + K//2+1,
                                    x-K//2:x + K//2+1]
            F_G.append(fenetre)
    return F_G


# In[181]:


#Definition avec ajout de pas
def fenetre_glissante(Img, K,pas_x,pas_y):
    h, w = Img.shape
    F_G = []
    for y in range(K, (h//pas_y)): 
        for x in range(K, (w//pas_x)):
            #x = (x*pas_x)
            fenetre = Img[(y*pas_y)-K//2:(y*pas_y) + K//2+1,
                                    (x*pas_x)-K//2:(x*pas_x) + K//2+1]
            F_G.append(fenetre)
        #y = (y*pas_y)
    return F_G




# In[199]:


#########################################################################
############--RECUPERATION DE QUELQUES IMAGES NEGATIVES D'ECOCUP--#######
#########################################################################

X_train_neg = []
#Récupère l'ensemble des chemins des images dans le dossier
dirName = ('C:/Users/thoma/Desktop/GI04/SY32/projet2/train/images-neg_pleine/*.jpg')
collection = imread_collection(dirName)


#Récupère 20 fenêtres random d'une centaine d'image négatives
for i in range(1,10):

    path = collection.files[i]
    path.replace("\\", "/")
    I = io.imread(path)
    #Car image couleur
    F_G = fenetre_glissante(I[:,:,0], 300,2, 2)
    for i in range(1,200):
        if len(F_G) == 0:
            break
        j = randrange(len(F_G))
        I = util.img_as_float(scale(F_G[j], scaling, scaling))
        I = I.flatten()
        X_train_neg.append(I)


# In[200]:


print(len(X_train_neg))


# In[6]:


########################################################
############--CREATION DE DATASET TRAIN ET TEST--#######
########################################################

#Variables temporaires pour randomize 
X = []
y = []

for i in range(1,len(X_train_pos)):
    X.append((X_train_pos[i],1))

for i in range(1,len(X_train_neg)):
    X.append((X_train_neg[i],0))

#RANDOMIZE POUR AVOIR DES X et Y DANS LE DESORDRE ET LES DISSOCIER EN DEUX ARRAYS
random.shuffle(X)
X, y = zip(*X)

from sklearn.model_selection import train_test_split
#SPLIT EN X_TRAIN, X_TEST, Y_TRAIN, Y_TEST
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

print(len(X_train))
print(len(X_test))
print(len(y_train))
print(len(y_test))


# In[7]:


############################--------------------------------------------------######################
###################################------Forêt aléatoire-------#####################################
############################--------------------------------------------------######################

from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier(n_estimators=10)
clf = clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print("Accuracy:",metrics.accuracy_score(y_test, y_pred))
#0.9077390470099137


# In[8]:


############################--------------------------------------------------################
#######################------CONVERTISSAGE DES DONNES EN MATRIX-------########################
############################--------------------------------------------------################

####----CONVERTISSAGE X_TEST----####
# insert 1 in every row for intercept b
X_test_mat = np.zeros((len(X_test), scaling*scaling+1))

for j in range(0,len(X_test)):
    for i in range(0,len(X_test[1])):
        X_test_mat[j,i] = X_test[j][i]
    # insert 1 in every row for intercept b
    X_test_mat[j,i+1] = 1


####----CONVERTISSAGE X_TRAIN----####
# insert 1 in every row for intercept b
X_train_mat = np.zeros((len(X_train), scaling*scaling+1))

for j in range(0,len(X_train)):
    for i in range(0,len(X_train[1])):
        X_train_mat[j,i] = X_train[j][i]
    # insert 1 in every row for intercept b
    X_train_mat[j,i+1] = 1


####----CONVERTISSAGE Y_TRAIN----####
y_train_mat = np.zeros((len(y_train), 1))


for j in range(0,len(y_train)):
    y_train_mat[j,0] = y_train[j]
    
####----CONVERTISSAGE Y_TEST----####
y_test_mat = np.zeros((len(y_test), 1))


for j in range(0,len(y_test)):
    y_test_mat[j,0] = y_test[j]
    
y_test = y_test_mat
y_train = y_train_mat
X_test = X_test_mat
X_train = X_train_mat


print("La matrice X_test est sous forme de matrix avec pour dimension : ",X_train_mat.shape)
print("La matrice X_train est sous forme de matrix avec pour dimension : ",X_test_mat.shape)
print("La matrice y_train est sous forme de matrix avec pour dimension : ",y_train_mat.shape)
print("La matrice y_test est sous forme de matrix avec pour dimension : ",y_test_mat.shape)


# In[195]:


############################--------------------------------------------------##########################################
#######################------########################################-------#######################################
############################--------------------------------------------------##########################################


# In[9]:


###################--------------------------------------------------#############
#######################------SUPPORT VECTOR MACHINE-------########################
###################--------------------------------------------------#############
###SOURCE ALGO
###---https://towardsdatascience.com/svm-implementation-from-scratch-python-2db2fc52e5c2---###
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split as tts
from sklearn.metrics import accuracy_score, recall_score, precision_score
from sklearn.utils import shuffle


##############################


# >> MODEL TRAINING << #
def compute_cost(W, X, Y):
    # calculate hinge loss
    N = X.shape[0]
    distances = 1 - Y * (np.dot(X, W))
    distances[distances < 0] = 0  # equivalent to max(0, distance)
    hinge_loss = regularization_strength * (np.sum(distances) / N)

    # calculate cost
    cost = 1 / 2 * np.dot(W, W) + hinge_loss
    return cost


# I haven't tested it but this same function should work for
# vanilla and mini-batch gradient descent as well
def calculate_cost_gradient(W, X_batch, Y_batch):
    # if only one example is passed (eg. in case of SGD)
    if type(Y_batch) == np.float64:
        Y_batch = np.array([Y_batch])
        X_batch = np.array([X_batch])  # gives multidimensional array

    distance = 1 - (Y_batch * np.dot(X_batch, W))
    dw = np.zeros(len(W))

    for ind, d in enumerate(distance):
        if max(0, d) == 0:
            di = W
        else:
            di = W - (regularization_strength * Y_batch[ind] * X_batch[ind])
        dw += di

    dw = dw/len(Y_batch)  # average
    return dw


#DESCENTE DE GRADIENT POUR AVOIR W OPTIMAL QUI MINIMISE LA FONCTION COUT
def sgd(features, outputs):
    max_epochs = 5000
    weights = np.zeros(features.shape[1])
    nth = 0
    prev_cost = float("inf")
    cost_threshold = 0.01  # in percent
    # stochastic gradient descent
    for epoch in range(1, max_epochs):
        # shuffle to prevent repeating update cycles
        X, Y = shuffle(features, outputs)
        for ind, x in enumerate(X):
            ascent = calculate_cost_gradient(weights, x, Y[ind])
            weights = weights - (learning_rate * ascent)

        # convergence check on 2^nth epoch
        if epoch == 2 ** nth or epoch == max_epochs - 1:
            cost = compute_cost(weights, features, outputs)
            print("Epoch is: {} and Cost is: {}".format(epoch, cost))
            # stoppage criterion
            if abs(prev_cost - cost) < cost_threshold * prev_cost:
                return weights
            prev_cost = cost
            nth += 1
    return weights


########################

#Fonction qui entraine les poids w 
def SVN_learning(X_train,X_test,y_train,y_test):

    # normalize data for better convergence and to prevent overflow
    #X_normalized = MinMaxScaler().fit_transform(X.values)
    #X = pd.DataFrame(X_normalized)

    # train the model
    print("training started...")
    W = sgd(X_train_mat, y_train_mat)
    print("training finished.")
    print("weights are: {}".format(W))

    # testing the model
    print("testing the model...")
    y_train_predicted = np.array([])
    for i in range(X_train.shape[0]):
        yp = np.sign(np.dot(X_train[i], W))
        y_train_predicted = np.append(y_train_predicted, yp)

    y_test_predicted = np.array([])
    for i in range(X_test.shape[0]):
        yp = np.sign(np.dot(X_test[i], W))
        y_test_predicted = np.append(y_test_predicted, yp)

    print("accuracy on test dataset: {}".format(accuracy_score(y_test, y_test_predicted)))
    print("recall on test dataset: {}".format(recall_score(y_test, y_test_predicted)))
    print("precision on test dataset: {}".format(recall_score(y_test, y_test_predicted)))
    
    return W

    
    
#fonction qui récupère les exemples négatifs et réentraine par dessus    
def SVN_prediction_image_neg(W):

    #List contenant les images fausses positives
    Faux_positifs = []
    
    #Récupère l'ensemble des chemins des images dans le dossier
    dirName = ('C:/Users/thoma/Desktop/GI04/SY32/projet2/train/images-neg_pleine/*.jpg')
    collection = imread_collection(dirName)

    #ON RECUPERE DES IMAGES FAUX POSITIVES POUR 20 IMAGES
    for i in range(1,10):
        
        #Test sur une nouvelle image pour chercher des faux positifs
        X_train_neg_new = []
        
        path = collection.files[i]
        path.replace("\\", "/")
        Img = io.imread(path)
        
        #On effectue une fenêtre glissante sur l'image
        X_train_neg_new = []
        F_G = fenetre_glissante(Img[:,:,0], K,15, 15)
        print(len(F_G))
        for i in range(0,len(F_G)):
            if len(F_G) == 0:
                break
            I = util.img_as_float(scale(F_G[i], scaling, scaling))
            I = I.flatten()
            X_train_neg_new.append(I)


        ####----CONVERTISSAGE X_TRAIN_NEG_NEW EN MATRIX----####
        # insert 1 in every row for intercept b
        X_train_neg_new_mat = np.zeros((len(X_train_neg_new), scaling*scaling+1))

        for j in range(0,len(X_train_neg_new)):
            for i in range(0,len(X_train_neg_new[1])):
                X_train_neg_new_mat[j,i] = X_train_neg_new[j][i]
            # insert 1 in every row for intercept b
            X_train_neg_new_mat[j,i+1] = 1

        X_train_neg_new = X_train_neg_new_mat

        # PREDICTION STEP
        print("testing the model...")
        y_train_predicted = np.array([])
        for i in range(X_train_neg_new.shape[0]):
            yp = np.sign(np.dot(X_train_neg_new[i], W))
            y_train_predicted = np.append(y_train_predicted, yp)

        #On cherche les faux positifs que l'on introduit dans notre base d'images négatives
        print(y_train_predicted)
        for i in range(1,len(F_G)):
            if (y_train_predicted[i] == 1):
                Faux_positifs.append(F_G[i])

        print("Nombre de faux positifs dans l''image : ",len(Faux_positifs)) 
    return Faux_positifs


# set hyper-parameters and call init
regularization_strength = 10000
learning_rate = 0.000001
W = SVN_learning(X_train,X_test,y_train,y_test)


# In[10]:


Faux_positifs = SVN_prediction_image_neg(W)


# In[72]:


############################--------------------------------------------------######################
#######################------CREATION D'IMAGES NEGATIVES INTERESSANTS-------########################
############################--------------------------------------------------######################

###---EN COURS---###

###----A FAIRE----###
#Boucler pour en plus de récupérer des faux positifs, réapprendre avec celles-ci 



#Test sur une nouvelle image pour chercher des faux positifs
X_train_neg_new = []
#Récupère l'ensemble des chemins des images dans le dossier
dirName = ('C:/Users/thoma/Desktop/GI04/SY32/projet2/train/images-neg_pleine/*.jpg')
collection = imread_collection(dirName)

#Prédiction sur 20 images et l'on prend les faux positifs
for i in range(1,20):
    #On effectue une fenêtre glissante sur l'image
    X_train_neg_new = []
    F_G = fenetre_glissante(Img[:,:,0], K,15, 15)
    print(len(F_G))
    for i in range(0,len(F_G)):
        if len(F_G) == 0:
            break
        I = util.img_as_float(scale(F_G[i], scaling, scaling))
        I = I.flatten()
        X_train_neg_new.append(I)

    #On utilise le classifieur sur l'image
    y_pred = clf.predict(X_train_neg_new)

    #On cherche les faux positifs que l'on introduit dans notre base d'images négatives
    Faux_positifs = []
    for i in range(1,len(F_G)):
        if (y_pred[i] == 1):
            Faux_positifs.append(F_G(i))
        else:
            Faux_positifs.append(0)
    print("Nombre de faux positifs dans l''image : ",len(Faux_positifs) - Faux_positifs.count(0))
    
    ###----A IMPLEMENTER---###
    
    #RECUPERER LES FAUX POSITIFS ICI PUIS REFAIRE UN FIT EN APPRENANT AVEC LES NOUVELLES DONNEES
    #FAIRE CA 5-10 FOIS

