import torch

from config import MODEL_PATH

def train(net, data, loss_function, optimizer, epochs, device):
    #Training
    net.train()
    for epoch in range(epochs):
        print(f"Epoch: {epoch + 1} of {epochs}")

        running_loss = 0.0 # loss acumulator for each epoch

        for i, (images, labels) in enumerate(data.train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            #forward pass
            outputs = net(images)
            # Calculate loss
            loss = loss_function(outputs, labels)
            #   backpropagation
            loss.backward()
            # update weights
            optimizer.step()

            running_loss += loss.item()

        print(f"Loss: {running_loss / len(data.train_loader):.4f}")
    torch.save(net.state_dict(), MODEL_PATH)
    print(f"Model saved in '{MODEL_PATH}'")

def  evaluate(net, data, device):
    correct = 0
    total = 0

    net.eval()

    with torch.no_grad():
        for images, labels in data.test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Accurracy: {accuracy}%")

