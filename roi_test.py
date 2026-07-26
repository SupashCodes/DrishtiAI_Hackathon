import cv2

cap = cv2.VideoCapture("test2.mov")
backSub = cv2.createBackgroundSubtractorMOG2(detectShadows=False)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
MIN_AREA = 2000

frame_num = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    fg_mask = backSub.apply(frame)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    areas = [cv2.contourArea(c) for c in contours]
    if areas:
        print(f"Frame {frame_num}: {len(areas)} contours, max area = {max(areas):.0f}")

    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Detected Motion (ROIs)", frame)
    cv2.moveWindow("Detected Motion (ROIs)", 10, 50)

    cv2.imshow("Cleaned Mask", fg_mask)
    cv2.moveWindow("Cleaned Mask", 70, 50)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()