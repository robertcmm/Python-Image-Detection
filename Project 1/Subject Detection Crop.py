import cv2
import numpy as np

# Load YOLO
net = cv2.dnn.readNetFromDarknet("yolov3.cfg", "yolov3.weights")
classes = open("coco.names").read().strip().split("\n")

# Load image
mel = cv2.imread("Mel.JPG")
img = cv2.resize(mel, None, fx=0.2, fy=0.2)
mask = np.zeros(img.shape[:2], np.uint8)
h, w = img.shape[:2]

# Prepare blob
blob = cv2.dnn.blobFromImage(img, 1/255, (416, 416), swapRB=True, crop=False)
net.setInput(blob)

# Forward pass
outputs = net.forward(net.getUnconnectedOutLayersNames())

boxes = []
confidences = []
class_ids = []

# Process detections
for output in outputs:
    for det in output:
        scores = det[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > 0.98:
            cx, cy, bw, bh = det[0:4]
            cx *= w
            cy *= h
            bw *= w
            bh *= h

            x = int(cx - bw / 2)
            y = int(cy - bh / 2)
            bw = int(bw)
            bh = int(bh)

            boxes.append([x, y, bw, bh])
            confidences.append(float(confidence))
            class_ids.append(class_id)

# Apply Non-Maximum Suppression
indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.5, nms_threshold=0.4)

offset = 100
# Draw final boxes
for i in indices:
    i = i[0] if isinstance(i, (list, tuple)) else i
    x, y, bw, bh = boxes[i]
    label = f"{classes[class_ids[i]]} {confidences[i]:.2f}"
    # cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
    # cv2.putText(img, label, (x, y - 10),
    #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # x1 = max(0, x - offset)
    # y1 = max(0, y - offset)
    # x2 = max(w, x + bw + offset)
    # y2 = max(y, y + bh + offset)

    # crop = img[y1:y2, x1:x2]
    # #crop = img[y:y+bh, x:x+bw]

    # cv2.imshow(f"Cropped {classes[class_ids[i]]}", crop)
    # cv2.waitKey(0)
    # cv2.destroyWindow(f"Cropped {classes[class_ids[i]]}")

    # x, y, w, h = 100, 50, 200, 300  # replace with your detection
    rect = (x, y, bw, bh)

    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)

    # GrabCut
    cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)

    # Create mask: 0 and 2 are background, 1 and 3 are foreground
    mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
    result = img * mask2[:, :, np.newaxis]

    cv2.imshow("Subject", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# cv2.imshow("Detections", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
