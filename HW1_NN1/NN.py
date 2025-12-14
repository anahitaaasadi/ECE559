import numpy as np
import matplotlib.pyplot as plt

def step_function(x: np.ndarray) -> np.ndarray:
    z = np.zeros(x.shape)
    for i in range(x.shape[0]):
      for j in range(x.shape[1]):
          z[i, j] = 1 if x[i, j] >= 0 else 0
    return z

x = np.random.uniform(-2, 2, 1000).reshape(-1, 1)
y = np.random.uniform(-2, 2, 1000).reshape(-1, 1)
bias1 = np.ones_like(x)
# print(f"shape of x: {x.shape}, shape of y: {y.shape}, shape of bias1: {bias1.shape}")
input_data = np.hstack([x, y, bias1])
# print(f"shape of input_data: {input_data.shape}")

w11 = np.array([1, -1, 1]).reshape(-1, 1)
# print(f"shape of w11: {w11.shape}")
w12 = np.array([-1, -1, 1]).reshape(-1, 1)
w13 = np.array([-1, 0, 0]).reshape(-1, 1)
w1 = np.hstack([w11, w12, w13])
# print(f"shape of w1: {w1.shape}")

out1 = step_function(np.dot(input_data, w1))
# print(f"shape of out1: {out1.shape}")

bias2 = np.ones_like(x)
# print(f"shape of bias2: {bias2.shape}")
input_data2 = np.hstack([out1, bias2])
# print(f"shape of input_data2: {input_data2.shape}")

w2 = np.array([1, 1, -1, -1.5]).reshape(-1, 1)
# print(f"shape of w2: {w2.shape}")

z = step_function(np.dot(input_data2, w2))
# print(f"shape of z: {z.shape}")

plt.scatter(x, y, c=["blue" if z[i]==0 else "red" for i in range(z.shape[0])])

i = np.linspace(-2, 2, 10)
plt.plot(-i + 1, i, color="black")
# plt.plot(i + 1, i, color="black")
plt.plot([0] * i.shape[0], i, color="black")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Output per Input")
plt.savefig("Q2.png")