# CIFAR-10 Image Classifier with PyTorch

A Convolutional Neural Network (CNN) built from scratch using PyTorch to classify images into 10 different categories. This repository is a study project focused on understanding the fundamentals of Deep Learning, neural network architectures.

## 🧠 About the Project

This project implements a complete pipeline for training and evaluating a computer vision model. It uses the classic **CIFAR-10 dataset**, which consists of 60,000 32x32 color images in 10 classes (planes, cars, birds, cats, deer, dogs, frogs, horses, ships, and trucks).

The main goal of this repository is educational, demonstrating how to structure a machine learning project with clean code, modular architecture, and device-agnostic processing (automatically switching between CPU and GPU).

## ✨ Features

* **Custom CNN Architecture:** A sequential model utilizing `Conv2d` layers, Max Pooling, and Fully Connected (`Linear`) layers.
* **Modular Design:** Separation of concerns across configuration, data loading, model architecture, training loop, and inference.
* **GPU Support:** Automatic detection and utilization of CUDA for faster training and inference.
* **Custom Inference:** An interactive CLI menu to load custom external images and get the model's predictions with confidence percentages.
* **Data Normalization:** Proper preprocessing of RGB images using `torchvision.transforms`.

## 📂 Project Structure

* `config.py`: Centralized hyperparameters (Epochs, Learning Rate, Batch Size) and constants.
* `dataset.py`: Data loading and transformation pipeline using PyTorch's `DataLoader`.
* `neural_network.py`: The core CNN architecture class.
* `trainer.py`: Training and evaluation loops, including loss calculation (CrossEntropy) and backpropagation.
* `predict.py`: Logic for processing custom external images and outputting classification probabilities.
* `main.py`: The interactive command-line interface tying everything together.