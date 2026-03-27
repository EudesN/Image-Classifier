import torch
import torchvision.transforms as transforms
from PIL import Image

from neural_network import NeuralNetwork
from config import CLASS_NAMES, MODEL_PATH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path = MODEL_PATH):
    net = NeuralNetwork()
    net.load_state_dict(torch.load(model_path, weights_only=True))

    net.to(device)
    net.eval()
    return net

def process_image(image_path):
    # resize image to fit in
    transform = transforms.Compose([transforms.Resize((32, 32)), 
                                    transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    image = Image.open(image_path).convert('RGB')
    image = transform(image)
    image = image.unsqueeze(0) # add batch dimension
    return image

# image_paths is a list of one or several image paths
def classify_images(image_paths, net = None):

    if net is None:
        net = load_model()
    net.eval()

    with torch.no_grad():
        for image_path in image_paths:
            image = process_image(image_path)
            image = image.to(device)
            output = net(image)
            probs            = torch.softmax(output, dim=1)[0]  
            confidence, predicted = torch.max(probs, 0)
            
            print("+--------------------------------------+")
            print(f"image: {image_path}")
            print(f"  Predicted : {CLASS_NAMES[predicted]}")
            print(f"  Confidence: {confidence.item() * 100:.2f}%\n")
            print("  All probabilities:")
            for name, prob in zip(CLASS_NAMES, probs):
                bar = '=' * int(prob.item() * 30)
                print(f"    {name:<8} {prob.item()*100:5.2f}%  {bar}")
            print()







