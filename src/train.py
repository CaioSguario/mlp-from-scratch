import numpy as np
from models.mlp import MLP
from data.ndist import *


if __name__ == "__main__":
    # Carrega os dados
    X, y = load_nist_dataset()

    classes, counts = np.unique(np.argmax(y, axis=1), return_counts=True)

    for classe, count in zip(classes, counts):
        print(f"Classe {classe}: {count} imagens")

    print("X min:", X.min())
    print("X max:", X.max())
    print("X mean:", X.mean())
    print("X dtype:", X.dtype)
    
    input_size = X.shape[1]   
    hidden_size = 128         
    output_size =  y.shape[1] 
    
    print(f"Formato dos dados de entrada (X): {X.shape}")
    print(f"Formato dos rótulos (y): {y.shape}")
    
    # Instancia o MLP
    mlp = MLP(input_size=input_size, hidden_size=hidden_size, output_size=output_size)
    
    # Executa o treinamento
    print("\nIniciando o treinamento do MLP...")
    mlp.train(X, y, epochs=600, lr=0.05)
    
    # Testa a inferência nas primeiras 10 amostras
    preds = mlp.inference(X[:10])
    print("\n--- Resultados de Teste (Primeiras 10 Amostras) ---")
    print("Predições do Modelo:", preds)
    print("Rótulos Reais:     ", np.argmax(y[:10], axis=1))
