import cv2
import mediapipe as mp
import numpy as np 
from scipy.spatial import distance
import os
from datetime import datetime
import threading

mp_face_mesh=mp.solutions.face_mesh
face_mesh=mp_face_mesh.FaceMesh(refine_landmarks=True)


def alarm():
    os.system("afplay /System/Library/Sounds/Glass.aiff")


def log_event(event):
    with open("log.csv", "a") as f:
        time_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"{time_now},{event}\n")



def eye_aspect_ratio(eye):
    A=distance.euclidean(eye[1],eye[5])
    B=distance.euclidean(eye[2],eye[4])
    C=distance.euclidean(eye[0],eye[3])
    ear=(A+B)/(2.0*C)
    return ear

def mouth_aspect_ratio(mouth):
    A=distance.euclidean(mouth[2],mouth[10])
    B=distance.euclidean(mouth[4],mouth[8])
    C=distance.euclidean(mouth[0],mouth[6])
    mar=(A+B)/(2.0*C)
    return mar


def head_pose(face_landmarks,frame):
    h,w,_=frame.shape

    image_points=np.array([
        (face_landmarks.landmark[1].x*w,face_landmarks.landmark[1].y*h),
        (face_landmarks.landmark[152].x*w,face_landmarks.landmark[152].y*h),
        (face_landmarks.landmark[33].x*w,face_landmarks.landmark[33].y*h),
        (face_landmarks.landmark[263].x*w,face_landmarks.landmark[263].y*h),
        (face_landmarks.landmark[61].x*w,face_landmarks.landmark[61].y*h),
        (face_landmarks.landmark[291].x*w,face_landmarks.landmark[291].y*h),
    ],dtype="double")


    model_points = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
    ])

    focal_length = w
    center=(w/2,h/2)

    camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
    ],dtype="double")

    dist_coeffs = np.zeros((4,1))  

    success, rotation_vector, translation_vector = cv2.solvePnP(
    model_points, image_points, camera_matrix,dist_coeffs)

    rmat, _ = cv2.Rodrigues(rotation_vector)

    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    up = angles[0]
    side = angles[1]
    tilt = angles[2]

    return up, side, tilt
    

cap=cv2.VideoCapture(0,cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

alarm_on = False


while True:
    ret,frame=cap.read()
    if not ret:
        break

    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h,w,_=frame.shape

            left_eye_idx=[33, 160, 158, 133, 153, 144]
            right_eye_idx=[362, 385, 387, 263, 373, 380]

            left_eye=[]
            right_eye=[]

            for idx in left_eye_idx:
                x=int(face_landmarks.landmark[idx].x*w)
                y=int(face_landmarks.landmark[idx].y*h)
                left_eye.append((x,y))
                cv2.circle(frame, (x,y),2 ,(0,255,0),-1)


            for idx in right_eye_idx:
                x=int(face_landmarks.landmark[idx].x*w)
                y=int(face_landmarks.landmark[idx].y*h)
                right_eye.append((x,y))
                cv2.circle(frame, (x,y),2 ,(0,255,0),-1)

            ear=(eye_aspect_ratio(left_eye)+eye_aspect_ratio(right_eye))/2
            print(f"ear:{ear}")

            mouth_idx=[78,81,13,311,308,402, 14, 178, 87, 95, 88, 191]
            mouth=[]
            for idx in mouth_idx:
                x=int(face_landmarks.landmark[idx].x*w)
                y=int(face_landmarks.landmark[idx].y*h)
                mouth.append((x,y))
                cv2.circle(frame, (x,y),2 ,(255,0,0),-1)

            mar=mouth_aspect_ratio(mouth)
            print(f"mar:{mar}")

            if ear<0.17:
                cv2.putText(frame,"DROWSYYY!!!",(50,50),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),3)
                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=alarm()).start()
                    log_event("DROWSY")
                else:
                    alarm_on=False
            if mar>1.1:
                cv2.putText(frame,"YAWINGGG!!",(50,100),cv2.FONT_HERSHEY_SIMPLEX, 2,(255,0,0),3)
                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=alarm()).start()
                    log_event("YAWING")
                else:
                    alarm_on=False
            up, side, tilt = head_pose(face_landmarks, frame)


            cv2.putText(frame, f"Angle tilt: {side:.2f}", (30,200),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)


            if abs(side) > 18:
                cv2.putText(frame, "LOOKING AWAYYY!!!", (30,250),cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=alarm()).start()
                    log_event("LOOKING AWAY")
                else:
                    alarm_on=False

    cv2.imshow("DRIVER MONITORING",frame)

    if cv2.waitKey(1) & 0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

    
