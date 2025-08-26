#___IMPORT DE BIBLIOTECAS___
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

#___CONFIGURAÇÕES INICIAIS___
DATA_DIR = 'dataset'
IMG_SIZE = (224, 224)
EPOCHS = 50
BATCH_SIZE = 32

#___FUNÇÃO PARA PROCESSAR AS IMAGENS___
def load_data():
    X = [] #Imagens processadas 
    y = [] #Rótulos

#___LISTA DE CLASSES___
    classes = [d for d in sorted(os.listdir(DATA_DIR)) 
               if os.path.isdir(os.path.join(DATA_DIR, d))]
    
    class_map = {name: i for i, name in enumerate(classes)}
    print(f"Classes detectadas: {classes}") #Mapeamento de classes

    for class_name in classes: #Informar qual classe está sendo processada
        class_path = os.path.join(DATA_DIR, class_name)
        print(f"Processando classe: {class_name}...")

        for image_name in os.listdir(class_path): #Percorre todas as imagens da pasta
            image_path = os.path.join(class_path, image_name)

            if not image_name.lower().endswith(('.png', '.jpg', '.jpeg')):#Ignora outros arquivos
                continue

            try:
                img = cv2.imread(image_path) #Lê a imagem
                if img is None:
                    print(f"[Aviso] Imagem inválida: {image_path}")#Se estiver corrompida,
                    continue

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)#Converte BGR para RGB
                img = cv2.resize(img, IMG_SIZE)#Redimensiona a imagem

                #Adiciona a imagem e o rótulo às listas
                X.append(img)
                y.append(class_map[class_name])

            except Exception as e:
                print(f"[Erro] Falha ao processar {image_path}: {e}")
    #Converte listas para arrays numpy e normaliza
    X = np.array(X, dtype='float32') / 255.0
    y = np.array(y)

    #Transforma rótulos em one-hot encoding
    y = to_categorical(y, num_classes=len(classes))

    #Divide os dados em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    return X_train, X_test, y_train, y_test, classes

#___EXECUTA A FUNÇÃO E EXIBE INFORMAÇÕES___
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, classes = load_data()
    print(f"Número de classes: {len(classes)}")
    print(f"Shape X_train: {X_train.shape}")
    print(f"Shape y_train: {y_train.shape}")
    print(f"Shape X_test: {X_test.shape}")
    print(f"Shape y_test: {y_test.shape}")
