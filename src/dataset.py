import torch
import torchvision
import torchvision.transforms as transforms

class DataSet:
    def __init__(self, data_dir='./data', batch_size=32, num_workers= 2):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
    # normalizar a imagem do RGB(0 a 255) para intervalo de -1 a 1
    # 0.5 para cada canal, 0.5 de desvio pardrão para cada  canal também
        self.transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        
        self.train_loader, self.test_loader = self._load_data()

    def _load_data(self):
        train_data = torchvision.datasets.CIFAR10('./data', train=True, transform=self.transform, download=True)
        test_data = torchvision.datasets.CIFAR10('./data', train=False, transform=self.transform, download=True)

        train_loader = torch.utils.data.DataLoader(train_data,  batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
        test_loader = torch.utils.data.DataLoader(test_data,  batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

        return train_loader, test_loader











