import cv2
import numpy as np

# create a blank black image with one white square drawn on it
img = np.zeros((300, 300), dtype=np.uint8)
cv2.rectangle(img, (100, 100), (180, 180), 255, -1)  # filled white square

contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Found {len(contours)} contours")

color_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
for c in contours:
    print("Area:", cv2.contourArea(c))
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(color_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imshow("Test", color_img)
cv2.waitKey(0)
cv2.destroyAllWindows()