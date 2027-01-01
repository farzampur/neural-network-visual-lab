# تمرین: تغییر روشنایی، زاویه و اندازه
import cv2, numpy as np
img=np.zeros((120,120),dtype=np.uint8); cv2.circle(img,(60,60),30,180,-1)
bright=cv2.convertScaleAbs(img,alpha=1,beta=50)
M=cv2.getRotationMatrix2D((60,60),25,1)
rotated=cv2.warpAffine(img,M,(120,120))
small=cv2.resize(img,(70,70))
cv2.imwrite("exercise-bright.png",bright); cv2.imwrite("exercise-rotated.png",rotated); cv2.imwrite("exercise-small.png",small)
print("سه نسخه تغییر یافته ذخیره شدند.")