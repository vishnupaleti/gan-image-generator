import torch
import numpy as np
import torch.nn as nn #nn stands for neural networks
class Generator(nn.Module): #importing nn.Module to inherit and create a neural network model
    def __init__(self, nz=100, ngf=64, nc=3): #nz: size of latent vector(g), ngf: size of feature maps(generators), nc: number of channels(colors), and init method is used  to initialize the model and automatically called when an object is created from a class
        super(Generator, self).__init__() #calling the constructor of the parent class nn.Module self is used to use the attributes and methods of the class
        self.main = nn.Sequential( #sequential function is used to stack layers of the neural network in a sequential manner
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False), 
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, input):
        return self.main(input)
    
    