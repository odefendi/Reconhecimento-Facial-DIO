#___IMPORT DAS BIBLIOTECAS___
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Flatten, Dense, Dropout
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.applications import VGG16 
from preprocess import load_data, IMG_SIZE, EPOCHS, BATCH_SIZE

#___CRIAÇÃO DO MODELO___
def create_model(num_classes):
    base_model = VGG16(weights='imagenet',  #Carrega o VGG16 (Transfer Learning)
                       include_top=False, 
                       input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)) #Tamanho da imagem
    
    base_model.trainable = False #Pesos congelados
    
    #Adicionando camadas para classificação
    model = Sequential([ #Cria Pipeline
        base_model, #VGG16 congelado
        Flatten(), #Achata a saída do VGG16
        Dense(256, activation='relu'), #Camada densa com 256 neurônios
        Dropout(0.5), #Dropout para evitar overfitting (50%)
        Dense(num_classes, activation='softmax') #Camada de saída com softmax
    ])
    
    #Compila o modelo
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

#___TREINO DO MODELO___
def train_model():
    X_train, X_test, y_train, y_test, classes = load_data() #Carrega os dados pré-processados
    num_classes = len(classes)#Contagem do Número de classes
    
    #Cria o modelo
    model = create_model(num_classes)
    model.summary()
    
    #Define callbacks
    callbacks = [
        EarlyStopping(patience=5, monitor='val_loss'), 
        ModelCheckpoint('rhcp_face_recognizer.h5', save_best_only=True)
    ]
    
    #Treina o modelo
    model.fit(X_train, y_train,
              epochs=EPOCHS, 
              batch_size=BATCH_SIZE, #QNTD de imagens por lote
              validation_data=(X_test, y_test), #Validação por época
              callbacks=callbacks) #Interrompe se não melhorar e salva o melhor modelo
    
    #Salva os rótulos das classes em um arquivo
    with open('class_labels.txt', 'w') as f:
        for item in classes:
            f.write("%s\n" % item)

    print("Treinamento concluído. Modelo salvo em rhcp_face_recognizer.h5")

#___EXECUTA O TREINO___
if __name__ == "__main__":
    train_model()