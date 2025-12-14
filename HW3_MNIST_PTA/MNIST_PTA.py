import numpy as np
import matplotlib.pyplot as plt
import idx2numpy

np.random.seed(0)

def step_function(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1, 0)

def one_hot_encode(y: int, num_classes: int = 10) -> np.ndarray:
    one_hot = np.zeros((num_classes, 1))
    one_hot[y] = 1
    return one_hot

def pick_one(x: np.ndarray, num_classes: int = 10) -> np.ndarray:
    y = np.zeros((num_classes, 1))
    y[np.argmax(x)] = 1
    return y

def PTA(x_train, d_train, w_init, n, eta, eps, num=0):
    W = w_init.copy()
    # print(f"x_images.shape: {x_train.shape}")
    
    # print(f"d_train: {d_train}")
    # print(f"d_labels.shape: {d_train.shape}")
    
    epoch = 0
    errors_train = []
    while True:
        error_train = 0
        for i in range(n):
            d = one_hot_encode(d_train[i]).reshape(-1, 1)
            x = x_train[i].reshape(-1, 1)
            v = np.dot(W, x)
            y = step_function(v).reshape(-1, 1)
            # print(f"d.shape: {d.shape}, x.shape: {x.shape}, y.shape: {y.shape}")
            # print(f"v: {v.T}, y: {y.T}, d: {d.T}, pick_one(v).T: {pick_one(v).T}")
            if not np.array_equal(pick_one(v), d):
                W += eta * (d - y) * x.T
                error_train += 1
        errors_train.append(error_train)
        
        epoch += 1
        
        print(f"Epoch {epoch}: Training errors = {error_train}")
        
        if (num == 0):
            if (errors_train[epoch - 1]/n <= eps) or (epoch >= 100):
                break
        else:
            if (errors_train[epoch - 1]/n <= eps):
                break
        
    print(f"Training completed in {epoch} epochs with {errors_train[-1]} errors out of {n} samples (Error rate: {errors_train[-1]/n:.4f})")
        
    plt.figure()
    plt.plot(range(1, epoch + 1), errors_train, marker='o')
    plt.title(f"Training Errors over Epochs (n={n}, eta={eta})")
    plt.xlabel("Epoch")
    plt.ylabel("Number of Training Errors")
    plt.savefig(f"training_errors_n_{n}_eta_{eta}_{num}.png")

    return W

def test_PTA(x_test, d_test, W):
        
    errors_test = 0
    for i in range(x_test.shape[0]):
        d = one_hot_encode(d_test[i]).reshape(-1, 1)
        x = x_test[i].reshape(-1, 1)
        v = np.dot(W, x)
        y = step_function(v).reshape(-1, 1)

        if not np.array_equal(pick_one(v), d):
            errors_test += 1
            
    print(f"Testing errors: {errors_test} out of {x_test.shape[0]} samples (Error rate: {errors_test/x_test.shape[0]:.4f})")\
    
    
if __name__ == "__main__":
    x_train = idx2numpy.convert_from_file("train-images.idx3-ubyte")
    d_train = idx2numpy.convert_from_file("train-labels.idx1-ubyte").reshape(-1, 1)
    x_test = idx2numpy.convert_from_file("t10k-images.idx3-ubyte")
    d_test = idx2numpy.convert_from_file("t10k-labels.idx1-ubyte")

    W = np.random.uniform(-1, 1, (10, 784))
    # print(f"W.shape: {W.shape}")
    print(f"Initial weight matrix W: {W}")

    # n_eta = [[50, 1, 0], [1000, 1, 0], [60000, 1, 0]]
    # for i in range(len(n_eta)):
    #     W_final =PTA(x_train=x_train,
    #         d_train=d_train,
    #         w_init=W,
    #         n=n_eta[i][0],
    #         eta=n_eta[i][1],
    #         eps=n_eta[i][2],
    #         num=0)
    #     print(f"Final weight matrix W after training: {W_final}")
        
    #     test_PTA(x_test=x_test,
    #              d_test=d_test,
    #              W=W_final)
        
    for i in range(3):
        W = np.random.uniform(-1, 1, (10, 784))
        print(f"Random initialization {i+1} weight matrix W: {W}")
        
        W_final =PTA(x_train=x_train,
            d_train=d_train,
            w_init=W,
            n=60000,
            eta=1,
            eps=0.15,
            num=i+1)
        print(f"Final weight matrix W after training: {W_final}")
        
        test_PTA(x_test=x_test,
                 d_test=d_test,
                 W=W_final)