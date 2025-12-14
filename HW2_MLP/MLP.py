import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

def main(w_opt: np.ndarray, w_init: np.ndarray, eta: float, n: int) -> None:
    
    def step_function(x: np.ndarray) -> np.ndarray:
        z = np.zeros(x.shape)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                z[i, j] = 1 if x[i, j] >= 0 else 0
        return z

    x1 = np.random.uniform(-1, 1, n).reshape(1, -1)
    x2 = np.random.uniform(-1, 1, n).reshape(1, -1)
    x0 = np.ones_like(x1)
    x = np.vstack([x0, x1, x2])
    # print(f"shape of x1: {x1.shape}")
    # print(f"shape of x0: {x0.shape}")
    # print(f"shape of x: {x.shape}")

    z = step_function(np.dot(w_opt.T, x))
    # print(f"shape of z: {z.shape}")

    plt.figure()
    z0 = (z == 0)
    z1 = (z == 1)
    plt.scatter(x1[z0], x2[z0], c="blue", marker="x", s=30, label="Output=0")
    plt.scatter(x1[z1], x2[z1], c="red",  marker="o", s=30, label="Output=1")

    i = np.linspace(-1, 1, n)
    # print(f"shape of i: {i.shape}")
    # print(f"shape of i.reshape(1, -1): {i.reshape(1, -1).shape}")
    # print(f"shape of (-1/w_opt[2, :] * (w_opt[0, :] + w_opt[1, :]*i)).reshape(-1, 1): {(-1/w_opt[2, :] * (w_opt[0, :] + w_opt[1, :]*i)).reshape(-1, 1).shape}")
    plt.plot(i.reshape(-1, 1), (-1/w_opt[2, :] * (w_opt[0, :] + w_opt[1, :]*i)).reshape(-1, 1), c="black", label="Decision Boundary")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Output per Input")
    plt.legend()
    plt.savefig(f"g_{n}.png")

    def PTA(x: np.ndarray, w: np.ndarray, z: np.ndarray, eta: float, max_epoch: int = 1000) -> np.ndarray:
        epoch = 0
        errors = 0
        errors_per_epoch = []
        w_init = w.copy()
        y = step_function(np.dot(w_init.T, x))
        # print(f"shape of y: {y.shape}")
        while (np.sum(y[0,:] != z[0,:])) and (epoch < max_epoch):
            epoch += 1
            for i in range(x.shape[1]):
                # print(f"shape of w_init: {w_init.shape}")
                # print(f"shape of x[:, i]: {x[:, i].shape}")
                # print(f"shape of x[:, i].reshape(-1, 1): {x[:, i].reshape(-1, 1).shape}")
                # print(f"shape of (z[0, i] + y[0, i]): {(z[0, i] + y[0, i]).shape}")
                w_init += eta * (z[0, i] - y[0, i]) * x[:, i].reshape(-1, 1)
                
            if epoch == 1:
                print(f"Weight update for eta = {eta} and n = {n} at epoch {epoch}:\n{w_init}")

            y = step_function(np.dot(w_init.T, x))
            
            errors = np.sum(y[0,:] != z[0,:])
            errors_per_epoch.append(errors)
                    
            # print(f"Epoch {epoch} misclassifications: {errors}")
            if errors == 0:
                break
            
        # print(f"Training completed in {epoch} epochs")
        plt.figure()
        z0 = (z == 0)
        z1 = (z == 1)
        plt.scatter(x1[z0], x2[z0], c="blue", marker="x", s=30, label="Output=0")
        plt.scatter(x1[z1], x2[z1], c="red",  marker="o", s=30, label="Output=1")

        i = np.linspace(-1, 1, n)
        # print(f"shape of i: {i.shape}")
        # print(f"shape of i.reshape(1, -1): {i.reshape(1, -1).shape}")
        # print(f"shape of (-1/w_init[2, :] * (w_init[0, :] + w_init[1, 0]*i)).reshape(-1, 1): {(-1/w_init[2, :] * (w_init[0, :] + w_init[1, 0]*i)).reshape(-1, 1).shape}")
        plt.plot(i.reshape(-1, 1), (-1/w_init[2, :]*(w_init[0, :] + w_init[1, :]*i)).reshape(-1, 1), c="black", label="Decision Boundary")
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.title("Output per Input")
        plt.legend()
        plt.savefig(f"g_{eta}_{n}.png")
        
        print(f"Final weights after training with eta = {eta}, n = {n}:\n{w_init}")
        print(f"Final number of misclassifications for eta = {eta}, n = {n}: {errors_per_epoch[-1]} at epoch {epoch}")
        return errors_per_epoch, epoch

    def run_MTA(x: np.ndarray, w: np.ndarray, eta: float, n: int) -> np.ndarray:
        errors_per_epoch, epoch = PTA(x, w_init, z, eta)
        plt.figure()
        plt.plot(range(1, epoch+1), errors_per_epoch)
        plt.xlabel("Epoch")
        plt.ylabel("Number of Misclassifications")
        plt.title("Number of Misclassifications per Epoch")
        plt.savefig(f"error_per_epoch_{eta}_{n}.png")
        
    run_MTA(x, w_init, eta, n)
    
if __name__ == "__main__":
    
    w0_opt = np.random.uniform(-1/4, 1/4, 1).reshape(1, -1)
    w1_opt = np.random.uniform(-1, 1, 1).reshape(1, -1)
    w2_opt = np.random.uniform(-1, 1, 1).reshape(1, -1)
    w_opt = np.vstack([w0_opt, w1_opt, w2_opt])
    # print(f"shape of w: {w_opt.shape}")
    print(f"Optimal weights: {w_opt}")
    
    w0_init = np.random.uniform(-1, 1, 1).reshape(1, -1)
    w1_init = np.random.uniform(-1, 1, 1).reshape(1, -1)
    w2_init = np.random.uniform(-1, 1, 1).reshape(1, -1)
    w_init = np.vstack([w0_init, w1_init, w2_init])
    # print(f"shape of w_init: {w_init.shape}")
    print(f"Initial random weights: {w_init}")

    for n in [100, 1000]:
        for eta in [0.1, 1, 10]:
            main(w_opt = w_opt, w_init = w_init, eta = eta, n = n)