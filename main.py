import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Камера жок')
    exit()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Кадр жок")
        break

    frame = cv2.flip(frame, 1)
    RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(RGB)
    fingers = 0

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark
            hand_label = handedness.classification[0].label

            if hand_label == "Right":
                if lm[4].x < lm[3].x:
                    fingers += 1
            else:
                if lm[4].x > lm[3].x:
                    fingers += 1

            for tip in (8, 12, 16, 20):
                if lm[tip].y < lm[tip - 2].y:
                    fingers += 1

    cv2.putText(frame, f"Fingers: {fingers}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
