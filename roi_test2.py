import cv2

cap = cv2.VideoCapture("test2.mov")
fps = cap.get(cv2.CAP_PROP_FPS)
backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

MIN_AREA = 50
REQUIRED_PERSISTENCE = 5

persistence_counter = 0
in_event = False
event_start = None
events = []
frame_num = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1
    timestamp = frame_num / fps

    fg_mask = backSub.apply(frame)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    significant = any(cv2.contourArea(c) >= MIN_AREA for c in contours)
    persistence_counter = persistence_counter + 1 if significant else 0

    if persistence_counter >= REQUIRED_PERSISTENCE and not in_event:
        in_event = True
        event_start = timestamp - (REQUIRED_PERSISTENCE / fps)
    elif persistence_counter == 0 and in_event:
        in_event = False
        events.append((round(event_start, 1), round(timestamp, 1)))

cap.release()

print(f"Total events detected: {len(events)}")
for i, (start, end) in enumerate(events, 1):
    print(f"Event {i}: {start}s to {end}s")