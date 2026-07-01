import cv2
import numpy as np
import tensorflow as tf
from tkinter import Tk, filedialog


model = tf.keras.models.load_model("hand_gesture_model.h5")


with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f]


root = Tk()
root.withdraw()


image_path = filedialog.askopenfilename(
    initialdir="testdata",
    title="Select a Test Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png"),
        ("All Files", "*.*")
    ]
)


if not image_path:
    print("No image selected!")
    exit()


image = cv2.imread(image_path)


img = cv2.resize(image, (128, 128))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)


prediction = model.predict(img, verbose=0)

index = np.argmax(prediction)
confidence = prediction[0][index] * 100

print("Predicted Gesture:", labels[index])
print(f"Confidence: {confidence:.2f}%")


cv2.putText(
    image,
    f"{labels[index]} ({confidence:.2f}%)",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.imshow("Prediction", image)
cv2.waitKey(0)
cv2.destroyAllWindows()