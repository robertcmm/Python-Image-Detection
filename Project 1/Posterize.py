import os

import cv2
import numpy as np

#Input Image
img = cv2.imread('Rodney.jpg')
resized_img = cv2.resize(img, (720, 640))

n = 4   # Number of levels of quantization

indices = np.arange(0,256)   # List of all colors 

divider = np.linspace(0,255,n+1)[1] # we get a divider

quantiz = (np.linspace(0,255,n)).astype(int) # we get quantization colors

color_levels = np.clip((indices/divider).astype(int),0,n-1) # color levels 0,1,2..

palette = quantiz[color_levels] # Creating the palette

im2 = palette[resized_img]  # Applying palette on image

im2 = cv2.convertScaleAbs(im2) # Converting image back to uint8

cv2.imshow('im2',im2)
cv2.waitKey(0)
cv2.destroyAllWindows()

#########

# resized_img[resized_img >= 100] = 255
# resized_img[resized_img < 100] = 0