# Import numpy for numerical operations
import numpy as np

# Step 1 : Define Input features

inputs = np.array([2.0,3.0,4.0])

# Step2 : Define Weights

weights=np.array([0.5,0.3,0.2])

# Step 3 : Define Bias

bias=1.0

# Step 4 : Calculate weighted sum
# Formula: z= (x1*w1+x2*ww2+x3*w3)+bias
weighted_sum= np.dot(inputs,weights)+bias

# Step 5 : Activation function
# ReLU : Rectified Linear Unit
# If value > 0 : return value
# If value is <=0 : return 0

def relu(x):
    return max(0,x)

# Step 6 : Final Output
# Pass the weighted sum through activationfunction

output=relu(weighted_sum)

# Step 7 : Display Results

print("Inputs : ",inputs)
print("Weights : ",weights)
print("Bias : ",bias)
print("Weighted Sum (z): ",weighted_sum)
print("Final output post relu : ",output)
