import torch
import torch.nn as nn
import torch.optim as optim
import os

from config import EPOCHS, LR, MOMENTUM, BATCH_SIZE, MODEL_PATH
from dataset import DataSet
from neural_network import NeuralNetwork
from trainer import train, evaluate
from predict import classify_images

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def print_header():
    print()
    print("+--------------------------------------+")
    print("|            Image Classifier          |")
    print("+--------------------------------------+")
    print("|  1. Train model                      |")
    print("|  2. Evaluate model                   |")
    print("|  3. Classify images(one or more)     |")
    print("|  0. Exit                             |")
    print("+--------------------------------------+")


def load_neural_network():
    net = NeuralNetwork()
    if os.path.exists(MODEL_PATH):
        net.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
        print(f"Model loaded from '{MODEL_PATH}'")
    else:
        print(f"No trained model found at '{MODEL_PATH}'")
    return net


def train_model():
    if os.path.exists(MODEL_PATH):
        op = input("A trained model already exists. Retrain? (y/n): ").strip().lower()
        if op != 'y':
            print("Training cancelled")
            return
    data = DataSet(batch_size=BATCH_SIZE)
    net = NeuralNetwork()

    net.to(device)
    print(f"Training on the device: {device}")

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=LR, momentum=MOMENTUM)

    train(net, data, loss_function, optimizer, EPOCHS, device)

def evaluate_model():
    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Train first")
        return
    data = DataSet(batch_size=BATCH_SIZE)
    net  = load_neural_network()

    net.to(device)
    print(f"Training on the device: {device}")

    evaluate(net, data, evaluate)

def classify_menu():
    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Train first")
        return
    
    print("Enter image paths one per line")
    print("Press Enter when done\n")

    paths = []

    while(True):
        path = input(f"  Image {len(paths) + 1}: ").strip()
        if path == '':
            break
        if not os.path.exists(path):
            print(f"Warning: image file not found, skipping '{path}'")
        else:
            paths.append(path)

    if not paths:
        print("No valid image paths provided")
        return
    
    net = load_neural_network()
    print()
    classify_images(paths, net=net)

def main():
    while(True):
        print_header()
        op = input("Choose an option: ").strip()

        if op == '1':
            train_model()
        elif op == '2':
            evaluate_model()
        elif op == '3':   
            classify_menu()
        elif op == '0':
            break
        else:
            print("Invalid option!")


if __name__ == '__main__':

    main()



