import cv2

cap = cv2.VideoCapture("test.mov")  
backSub = cv2.createBackgroundSubtractorMOG2()

while True:
    ret, frame = cap.read()
    if not ret:
        break  # video ended

    fg_mask = backSub.apply(frame)

    cv2.imshow("Original", frame)
    cv2.imshow("Motion Mask", fg_mask)

    if cv2.waitKey(30) & 0xFF == ord('q'):  # press q to quit early
        break

cap.release()
cv2.destroyAllWindows()