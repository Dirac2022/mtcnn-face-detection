from mtcnn import MTCNN
import cv2

# Initialize the MTCNN detector
detector = MTCNN()

# Initialize the video capture object for the default camera
cap = cv2.VideoCapture(0)

while True:
    # Read the frame from the camera
    ret, frame = cap.read()
    
    # Detect faces using MTCNN
    faces = detector.detect_faces(frame)
    
    # Draw bounding boxes arond the faces
    for face in faces:
        x, y, w, h = face['box']
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
    # Show the resulting frame
    cv2.imshow('Real-time Face Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()