import cv2 as cv
from ultralytics import YOLO
import torch
import os
from model import cnn
import time
from torchvision import transforms

#models
cnn_model = cnn()
cnn_model.load_state_dict(torch.load('model/best_model.pth'))
face_model = YOLO('model/yolov8n-face.pt')


#load webcam
cam = cv.VideoCapture(0)

#run program loop
while cam.isOpened():
    #start time
    start = time.time()

    #check wwebcam
    if not cam.isOpened():
        print('WebCam FAULTY!!')

    #read video frame from webcam
    ret,frame = cam.read()

    #check ret
    if not ret:
        break

    #detect face inference
    face_inf = face_model.track(frame,persist=True,conf=0.5)
    boxes = face_inf[0].boxes
    num_of_face = len(boxes)
    
    #loop boxes for coordinate
    for box in boxes:
        #coordinates
        x1,y1,x2,y2 = map(int,box.xyxy[0])
        #confidence
        conf = box.conf[0]
        #face
        face = frame[y1:y2,x1:x2]

        #face preprocesing
        transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((240,240)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
        ])

        face_image = cv.cvtColor(face,cv.COLOR_BGR2RGB)
        face_image = transform(face_image).unsqueeze(0)

        #inference
        cnn_model.eval()
        with torch.no_grad():            
            class_inf = cnn_model(face_image)
        
        actual_fames = ['majeed','mam','sunday']
        class_num = torch.argmax(class_inf,1)
        face_name = actual_fames[class_num]

        #rectangle
        cv.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
        #write
        cv.putText(
            frame,
            f'{face_name}, Conf:{conf:.2f}',
            (x1,y1-10),
            cv.FONT_HERSHEY_COMPLEX_SMALL,
            1,
            (0,255,255),
            1
        )

    #fps calculation
    end = time.time()
    fps = 1/(end-start)
    #put text fps
    cv.putText(
        frame,
        f'Fps:{fps:.5f}',
        (0,20),
        cv.FONT_HERSHEY_COMPLEX_SMALL,
        1,
        (0,100,255),
        2
    )
    #number of faces
    cv.putText(
        frame,
        f'Number Of Faces:{num_of_face}',
        (0,40),
        cv.FONT_HERSHEY_COMPLEX_SMALL,
        1,
        (0,100,255),
        2
    )

    #keys
    key = cv.waitKey(1) & 0XFF

    #SHOW VIDEO
    cv.imshow('video window',frame)

    #logic
    if key == ord('q'):
        break
    elif key == ord('s'):
        current_time = time.time()
        cv.imwrite(f'screen_shot/{current_time}.jpg',frame)    


cam.release()
cv.destroyAllWindows()


