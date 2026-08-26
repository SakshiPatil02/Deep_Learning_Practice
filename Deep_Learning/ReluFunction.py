# Artificial Neuron with ReLU activation
import matplotlib.pyplot as plt
import numpy as np

# Step 1 : Activation Function (ReLU)
# ReLU : Recified Linear Unit : max(0,x)
# if x > 0 : return x
# if x <= 0 : return 0

def relu(x):
    return max(0,x)

# Step 2 : Neuron Forward pass function
# This function simulates a single artificial neuron
# It performs
# 1. Wight and input multiplication
# 2. Summation + Bias
# 3. Passing the weighted sum to activation function

def neuron_forward_pass(inputs,weights,bias):

    print("Neuron calculation starts")

    # Display Inputs, wights and bias
    print("Inputs : ",inputs)
    print("Weights : ",weights)
    print("Bias : ",bias)

    # Step 2.1 weighted sum calculation
    # Formula : z = (w1*x1 + w2*x2 + w3*x3) + bias
    z=sum(w*x for w,x in zip(weights,inputs)) + bias
    print("Weighted sum is : ",z)

    # Step 2.2 Activation Function
    y_hat=relu(z)
    print("Activation function applied ")
    print("Activation function used : ReLU")
    print("Output of activation function : ",y_hat)
    print("Neuron calculation ended.")
    return z,y_hat



def main():
    # Neuron Demo
    # Inputs (Features)
    inputs=[1.0,2.0,3.0]
    # Corresponding weights
    weights=[0.6,0.4,-0.2]
    # Bias value
    bias=0.5
    # Perform forward prapogation
    z,y_hat=neuron_forward_pass(inputs,weights,bias)
    # Plot relu
    plot_relu()

# Step 3: Plot ReLU function
# This helps to visualize how relu behaves

def plot_relu():
    # Generate range of values for z
    z_value=np.linspace(-10,10,200)

    # Applu ReLU on all values
    relu_values=np.maximum(0,z_value)

    # Plot Graph
    plt.figure(figsize=(8,5))
    plt.plot(z_value,relu_values,label="ReLU Function",linewidth=2,color="green")

    # Axis lines
    plt.axhline(y=0,color="black",linewidth=0.5)
    plt.axvline(x=0,color="gray",linestyle="--")

    # Labels and title
    plt.title("ReLU Activation Function",fontsize=16)
    plt.xlabel("Input (z) ",fontsize=14)
    plt.ylabel("Output",fontsize=14)

    # Grid and Legend
    plt.grid(True,linestyle="--",alpha=0.6)
    plt.legend()

    # Show Graph
    plt.show()
        
if __name__=="__main__":
    main()


