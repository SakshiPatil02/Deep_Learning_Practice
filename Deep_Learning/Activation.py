import math
import numpy as np
import matplotlib.pyplot as plt
x1=2
x2=3
w1=0.4
w2=0.6
bias=0.5
z=x1*w1+x2*w2+bias

def sigmoidX(z):

    sigmoid=1/(1+math.exp(-z))
    if sigmoid >= 0.5:
        print("Sigmoid Output is close to 1")
    else:
        print("Sigmoid Output is close to 0")  

def relu(z):
    result=max(0,z)
    print("Relu output : ",z)  

def tanh(z):
    op=(math.exp(z)-math.exp(-z))/(math.exp(z)+math.exp(-z))
    print("Tan h output : ",op)

sigmoidX(z)
relu(z)
tanh(z)

sequence=np.random(-10,10)
plt.figure(4,4)
plt.xscale(-10,10)
plt.yscale(-1,int(z+1))
plt.xlabel("Random Input")
plt.ylabel("Output Activation")
plt.grid(True)
plt.show

