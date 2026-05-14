import numpy as np
def tanh(x):
    return np.tanh(x)

# Derivative of tanh
def tanh_derivative(x):
    return 1 - np.tanh(x)**2


i1 = 0.05
i2 = 0.10

target_o1 = 0.01
target_o2 = 0.99

np.random.seed(1)

w1 = np.random.uniform(-0.5, 0.5)
w2 = np.random.uniform(-0.5, 0.5)
w3 = np.random.uniform(-0.5, 0.5)
w4 = np.random.uniform(-0.5, 0.5)

w5 = np.random.uniform(-0.5, 0.5)
w6 = np.random.uniform(-0.5, 0.5)
w7 = np.random.uniform(-0.5, 0.5)
w8 = np.random.uniform(-0.5, 0.5)

# Biases
b1 = 0.5
b2 = 0.7

# Learning Rate
lr = 0.1



# Hidden layer
net_h1 = (i1 * w1) + (i2 * w2) + b1
net_h2 = (i1 * w3) + (i2 * w4) + b1

out_h1 = tanh(net_h1)
out_h2 = tanh(net_h2)

# Output layer
net_o1 = (out_h1 * w5) + (out_h2 * w6) + b2
net_o2 = (out_h1 * w7) + (out_h2 * w8) + b2

out_o1 = tanh(net_o1)
out_o2 = tanh(net_o2)

# ERROR CALCULATION


E_o1 = 0.5 * (target_o1 - out_o1) ** 2
E_o2 = 0.5 * (target_o2 - out_o2) ** 2

E_total = E_o1 + E_o2

# PRINT OUTPUTS

print("========== FORWARD PASS ==========")

print(f"Hidden neuron h1 output = {out_h1}")
print(f"Hidden neuron h2 output = {out_h2}")

print(f"\nOutput neuron o1 = {out_o1}")
print(f"Output neuron o2 = {out_o2}")

print(f"\nTotal Error = {E_total}")


# BACKPROPAGATION

# ----- Output Layer Gradients -----

delta_o1 = (target_o1 - out_o1) * tanh_derivative(net_o1)
delta_o2 = (target_o2 - out_o2) * tanh_derivative(net_o2)

# Gradients for output weights
dw5 = lr * delta_o1 * out_h1
dw6 = lr * delta_o1 * out_h2

dw7 = lr * delta_o2 * out_h1
dw8 = lr * delta_o2 * out_h2

# Update output weights
w5 += dw5
w6 += dw6

w7 += dw7
w8 += dw8


# ----- Hidden Layer Gradients -----

delta_h1 = (
    (delta_o1 * w5) + (delta_o2 * w7)
) * tanh_derivative(net_h1)

delta_h2 = (
    (delta_o1 * w6) + (delta_o2 * w8)
) * tanh_derivative(net_h2)

# Gradients for hidden weights
dw1 = lr * delta_h1 * i1
dw2 = lr * delta_h1 * i2

dw3 = lr * delta_h2 * i1
dw4 = lr * delta_h2 * i2

# Update hidden weights
w1 += dw1
w2 += dw2

w3 += dw3
w4 += dw4

# PRINT UPDATED WEIGHTS

print("\n========== BACKPROPAGATION ==========")

print("\nUpdated Weights:")

print(f"w1 = {w1}")
print(f"w2 = {w2}")
print(f"w3 = {w3}")
print(f"w4 = {w4}")

print(f"w5 = {w5}")
print(f"w6 = {w6}")
print(f"w7 = {w7}")
print(f"w8 = {w8}")