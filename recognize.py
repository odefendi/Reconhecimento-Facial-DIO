#___IMPORT DAS BIBLIOTECAS___
import cv2
import numpy as np
import tensorflow as tf
from mtcnn.mtcnn import MTCNN
import os

#___CONFIGURAÇÕES INICIAIS___
TEST_IMAGE_PATHS = ['rhcp_group.png', 'also_rhcp_group.png'] #Imagens que serão detectadas

RECOGNIZER_MODEL_PATH = 'rhcp_face_recognizer.h5'#Nome do modelo treinado

#___CARREGA O MODELO JÁ TREINADO___
try:
    recognizer = tf.keras.models.load_model(RECOGNIZER_MODEL_PATH)
except Exception as e:
    print(f"Erro ao carregar o modelo de reconhecimento: {e}")
    print("Certifique-se de que o arquivo", RECOGNIZER_MODEL_PATH, "existe.")
    exit()

#___CARREGA OS RÓTULOS___
try:
    with open('class_labels.txt', 'r') as f:
        class_labels = [line.strip() for line in f]
except FileNotFoundError:
    print("Erro: O arquivo 'class_labels.txt' não foi encontrado. Execute o train.py para criá-lo.")
    exit()

#___INICIALIZA O MTCNN___
detector = MTCNN()

#___FUNÇÃO PARA RECONHECER FACES NA IMAGEM___
def recognize_faces_in_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Erro: Não foi possível carregar a imagem em {image_path}")
        return
    
    #Converte a imagem para RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    #Detecta as faces
    detected_faces = detector.detect_faces(img_rgb)
    print(f"Número de faces detectadas em {image_path}: {len(detected_faces)}")

    #Limita a face detectada em BBox
    for face in detected_faces:
        x, y, width, height = face['box']
        
        if width <= 0 or height <= 0:
            continue

        #Recorte de faces e redimensionamento   
        face_img = img_rgb[y:y+height, x:x+width]
        if face_img.size == 0:
            continue 
        face_img = cv2.resize(face_img, (224, 224)) 
        face_img = np.expand_dims(face_img, axis=0)
        face_img = face_img.astype('float32') / 255.0

        #Predição do modelo
        predictions = recognizer.predict(face_img, verbose=0)[0] #Array de probabilidades de cada classe
        predicted_class_index = np.argmax(predictions) #Classe com maior probabilidade
        confidence = predictions[predicted_class_index] #Probabilidade da classe prevista
        predicted_label = class_labels[predicted_class_index] #Nome da classe prevista
        
        #Desenha o retângulo e o rótulo na imagem
        label = f"{predicted_label} ({confidence:.2f})"
        cv2.rectangle(img, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    #Salva a imagem com as detecções
    output_path = f"recognized_{os.path.basename(image_path)}"
    cv2.imwrite(output_path, img)
    print(f"Imagem com bounding boxes salva em {output_path}")

#___EXECUTA A FUNÇÃO PARA CADA IMAGEM DE TESTE___
if __name__ == "__main__":
    for image_path in TEST_IMAGE_PATHS:
        recognize_faces_in_image(image_path)