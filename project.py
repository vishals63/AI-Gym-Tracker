import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Function to calculate angle between 3 points
def calculateangle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return angle

# Open webcam
cap = cv2.VideoCapture(0)

count = 0
stage = None

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        results = pose.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            landmarks = results.pose_landmarks.landmark

            # Get left arm keypoints
            h, w, _ = image.shape
            shoulder = (int(landmarks[11].x * w), int(landmarks[11].y * h))
            elbow = (int(landmarks[13].x * w), int(landmarks[13].y * h))
            wrist = (int(landmarks[15].x * w), int(landmarks[15].y * h))

            # Calculate elbow angle
            angle = calculateangle(shoulder, elbow, wrist)

            # Display angle on image
            cv2.putText(image, str(int(angle)),
                        (elbow[0] + 10, elbow[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0), 2, cv2.LINE_AA)

            # Repetition logic
            if angle > 160:
                stage = "down"
            if angle < 50 and stage == "down":
                count += 1
                stage = "up"
                print(count)

        # Show the count on screen
        cv2.putText(image, f"Reps: {count}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (255, 0, 0), 3, cv2.LINE_AA)

        # Display the image
        cv2.imshow('Pose Estimation', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
