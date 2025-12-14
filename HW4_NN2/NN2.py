import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

eta = 0.01
epochs = 10_000
n = 300
N = 24

x = np.random.uniform(0, 1, (n, 1))                 # (n, 1)
nu = np.random.uniform(-1/10, 1/10, (n, 1))         # (n, 1)
d = np.sin(20 * x) + 3 * x + nu                     # (n, 1)

plt.figure()
plt.scatter(x, d, label='Data', color='blue')
plt.legend()
plt.title('Training Data')
plt.xlabel('Input x')
plt.ylabel('Desired Output d')
# plt.savefig('train.png')
plt.show()

w0 = np.random.randn(N, 1) * 2                      # (N, 1)
b0 = np.zeros((N, 1))                               # (N, 1)
w1 = np.random.randn(1, N) * 2                      # (1, N)
b1 = np.zeros((1, 1))                               # (1, 1)

errors = []
for epoch in range(epochs):
    error = 0
    for i in range(n):
        xi = x[i].reshape(1, 1)                     # (1, 1)
        di = d[i].reshape(1, 1)                     # (1, 1)

        v0 = w0 @ xi + b0                           # (N, 1)
        y0 = np.tanh(v0)                            # (N, 1)
        v1 = w1 @ y0 + b1                           # (1, 1)
        y1 = v1                                     # (1, 1)

        error += np.sum((di - y1) ** 2)             # (1, 1)
        
        delta1 = -2 * (di - y1)                     # (1, 1)
        delta0 = 1 - y0**2                          # (N, 1)
        
        w0 -= eta * delta1 * w1.T * delta0 * xi     # (N, 1)
        b0 -= eta * delta1 * w1.T * delta0          # (N, 1)
        
        w1 -= eta * delta1 * y0.T                   # (1, N)
        b1 -= eta * delta1                          # (1, 1)
    
    MSE = error / n    
    errors.append(MSE)
    # print(f'Epoch {epoch+1}/{epochs}, MSE: {MSE: .5f}, eta: {eta: .5f}')
    if (epoch > 0) and (MSE > errors[-2]):
        eta *= 0.9
        
    # if MSE < 0.005:
    #     print(f'Training stopped at epoch {epoch} with MSE: {MSE: .5f}')
    #     break

plt.figure()
plt.plot(errors)
plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error (MSE)')
plt.title('Training Error Per Epoch')
# plt.savefig('training_error_per_epoch.png')
plt.show()

x_test = np.linspace(0, 1, n).reshape(-1, 1)
nu_test = np.random.uniform(-1/10, 1/10, (n, 1))
d_test = np.sin(20 * x_test) + 3 * x_test + nu_test

# y_test = (w1 @ np.tanh(w0 @ x_test.T + b0) + b1).T
# MSE_test = np.mean((d_test - y_test) ** 2)
# print(f'Test MSE: {MSE_test: .5f}')

y = (w1 @ np.tanh(w0 @ x.T + b0) + b1).T
print(f'Training MSE: {np.mean((d - y) ** 2): .5f}')

# plt.figure()
# plt.scatter(x_test, d_test, label='Desired Output d', color='blue')
# plt.plot(x_test, y_test, label='Neural Network Output y', color='red')
# plt.legend()
# plt.title('Test Data and Neural Network Output')
# plt.xlabel('Input x')
# plt.ylabel('Output')
# # plt.savefig('test.png')
# plt.show()

plt.figure()
plt.scatter(x, d, label='Desired Output d', color='blue')
plt.scatter(x, y, label='Neural Network Output y', color='red')
plt.legend()
plt.title('Training Data and Neural Network Output')
plt.xlabel('Input x')
plt.ylabel('Output')
# plt.savefig('train2.png')
plt.show()

# x.sort(axis=0)
# plt.figure()
# plt.scatter(x, d, label='Desired Output d', color='blue')
# plt.plot(x, y, label='Neural Network Output y', color='red')
# plt.legend()
# plt.title('Training Data and Neural Network Output')
# plt.xlabel('Input x')
# plt.ylabel('Output')
# # plt.savefig('train3.png')
# plt.show()