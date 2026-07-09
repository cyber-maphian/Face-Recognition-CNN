import cv2 as cv
from ultralytics import YOLO
import os

#yolo face model
model = YOLO('model/yolov8n-face.pt')
#input folder
folder = 'ti/'

num = 0
for i in os.listdir(folder):
    file_name = i
    img = cv.imread(f'{folder}{i}')
    #run inference
    inf = model.track(img,persist=True,conf=0.5)
    boxes = inf[0].boxes

    
    for box in boxes:
        num+=1
        #get coordinate
        x1,y1,x2,y2 = map(int,box.xyxy[0])
        #get face
        face = img[y1:y2,x1:x2]
        #resize face
        face = cv.resize(face,(128,128))
        #save image
        cv.imwrite(f'dataset/{file_name}',face)
        print(f'image:{file_name} saved {num}')

        
print('DONE!!')