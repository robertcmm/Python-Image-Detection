import os

import cv2
import numpy as np

#Input Image
img = cv2.imread('Rodney.jpg')
resized_img = cv2.resize(img, (720, 640))

#BLURING
# k_size = 7
# img_blur = cv2.blur(img, (k_size, k_size))

# #Convert Color
# gray = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

# #Threshold
# ret, thresh = cv2.threshold(gray, 85, 255, cv2.THRESH_BINARY)

# #Edge Detection
# img_edge = cv2.Canny(thresh, 100, 200)

# #Show Image
# cv2.imshow("My image", thresh)
# cv2.imshow("img_edge", img_edge)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


# cv2.imshow("Gray", resized_img)
# cv2.waitKey(0)
# cv2.imwrite('char_out.png', img)