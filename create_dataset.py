import os
import pickle
import cv2
import mediapipe as mp
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

DATA_DIR = './data'

data = []
labels = []

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

with HandLandmarker.create_from_options(options) as landmarker:

    for dir_ in os.listdir(DATA_DIR):
        for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):

            data_aux = []
            x_ = []
            y_ = []

            img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=img_rgb
            )

            results = landmarker.detect(mp_image)

            if results.hand_landmarks:

                for hand_landmarks in results.hand_landmarks:

                    # Récupération coordonnées
                    for landmark in hand_landmarks:
                        x_.append(landmark.x)
                        y_.append(landmark.y)

                    # Normalisation
                    for landmark in hand_landmarks:
                        data_aux.append(landmark.x - min(x_))
                        data_aux.append(landmark.y - min(y_))

                    # Dessiner landmarks sur l'image
                    h, w, _ = img.shape
                    for landmark in hand_landmarks:
                        cx = int(landmark.x * w)
                        cy = int(landmark.y * h)
                        cv2.circle(img_rgb, (cx, cy), 5, (0, 255, 0), -1)

                # Ajouter dataset
                data.append(data_aux)
                labels.append(dir_)

                # Afficher image avec plt
                # plt.imshow(img_rgb)
                # plt.title(f'Label: {dir_}')
                # plt.axis('off')
                # plt.show()

# Sauvegarder dataset
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("Dataset saved into data.pickle")