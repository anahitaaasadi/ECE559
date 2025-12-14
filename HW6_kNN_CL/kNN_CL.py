from sklearn.datasets import load_iris
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import itertools

iris = load_iris()
X, Y = iris.data, iris.target
rng = np.random.default_rng(0)
# indices = rng.permutation(len(X))
# X = X[indices]
# Y = Y[indices]
X = (X - X.mean(axis=0)) / X.std(axis=0)
num_samples = X.shape[0]
num_features = X.shape[1]

# global values
num_clusters = 3
eta = 1
epochs = 100

# weight initialization
w_init = rng.choice(num_samples, size=num_clusters, replace=False)

# copy so we don't modify X by creating a pointer
ws = X[w_init].copy()
k_centers = X[w_init].copy()


def competitive_learning(X, ws, eta, epochs):
    init_w = ws.copy()
    for _ in range(epochs):
        for i in range(num_samples):
            x = X[i]
            dists = np.sum((init_w - x) ** 2, axis=1)
            w_winner = np.argmin(dists)
            w_mask = w_mask = np.array([1 if k == w_winner else 0 for k in range(num_clusters)]).reshape(-1, 1)
            
            init_w += eta * (x - init_w) * w_mask
            
    predicted_Y = []
    for i in range(num_samples):
        x = X[i]
        dists = np.sum((init_w - x)**2, axis=1)
        w_winner = np.argmin(dists)
        predicted_Y.append(w_winner)
        
    print("\nSample i | Cluster assigned")
    for i, c in enumerate(predicted_Y[:6], start=1):
        print(f"{i:<8} | {c}")
            
    return init_w, predicted_Y
        
        
def kmeans(X, ws, epochs):
    centers = ws.copy()
    for _ in range(epochs):

        clusters = np.zeros(num_samples, dtype=int)
        for i in range(num_samples):
            x = X[i]
            dists = np.sum((centers - x) ** 2, axis=1)
            clusters[i] = np.argmin(dists)

        new_centers = np.zeros_like(centers)
        for c in range(num_clusters):
            (idx, ) = np.where(clusters == c)
            new_centers[c] = X[idx].mean(axis=0)
        centers = new_centers
        
    print("\nSample i | Cluster assigned")
    for i, c in enumerate(clusters[:6], start=1):
        print(f"{i:<8} | {c}")

    return centers, clusters
            

# def mapper(predicted_Y, Y):
#     counter = {}
#     for i in range(num_samples):
#         if predicted_Y[i] not in counter:
#             counter[predicted_Y[i]] = [Y[i]]
#         else:
#             counter[predicted_Y[i]].append(Y[i])
            
#     def majority(labels):
#         counts = {}
#         for label in labels:
#             if label not in counts:
#                 counts[label] = 1
#             else:
#                 counts[label] += 1

#         majority_label = [label for label in counts if counts[label] == max(counts.values())]

#         return majority_label[0]
            
#     pred_to_true = {}
#     for i in counter:
#         pred_to_true[i] = majority(counter[i])
        
#     return pred_to_true


# 1-to-1 mapping
def mapper(predicted_Y, Y):
    
    cluster_counts = {c: {} for c in range(num_clusters)}
    for i in range(num_samples):
        cluster_counts[predicted_Y[i]][Y[i]] = cluster_counts[predicted_Y[i]].get(Y[i], 0) + 1

    best_mapping = None
    best_correct = -1
    for perm in itertools.permutations(range(num_clusters)):
        
        correct = 0
        for i in range(num_clusters):
            correct += cluster_counts[i].get(perm[i], 0)
            
        if correct > best_correct:
            best_correct = correct
            best_mapping = {i: perm[i] for i in range(num_clusters)}

    print("\nCluster | Mapped-to true label (1-to-1)")
    for i in sorted(best_mapping):
        print(f"{i:<7} | {best_mapping[i]}")

    return best_mapping


def confusion_matrix_element(predicted_Y, Y, pred_to_true):
    confusion_matrix = np.zeros((num_clusters, num_clusters), dtype=int)
    for i in range(num_samples):
        true_label = Y[i]
        pred_label = pred_to_true[predicted_Y[i]]
        confusion_matrix[true_label, pred_label] += 1
        
    print([f"{j}" for j in range(confusion_matrix.shape[1])])
    for i in range(confusion_matrix.shape[0]):
        row = f"{i:<3}" + "".join(str(x) for x in confusion_matrix[i])
        print(row)
        
    return confusion_matrix


def accuracy(predicted_Y, Y, pred_to_true):
    sum_ = sum([1 if pred_to_true[predicted_Y[i]] == Y[i] else 0 for i in range(num_samples)])
    return sum_/150

    
print("\nSample i | True label")
for i, t in enumerate(Y[:6], start=1):
    print(f"{i:<8} | {t}")
        
print("\n--- Competitive Learning ---")
w_cl, predicted_Y_cl = competitive_learning(X, ws, eta, epochs)
print("Competitive learning final weights:")
print(f"w1: {w_cl[0]}")
print(f"w2: {w_cl[1]}")
print(f"w3: {w_cl[2]}")
    
print(f"Competitive learning predicted to True labels mapping:")
pred_to_true_cl = mapper(predicted_Y_cl, Y)

print("\nTrue | Predicted")
for i in range(6):
    print(f"{Y[i]:<4} | {pred_to_true_cl[predicted_Y_cl[i]]}")

print(f"Competitive learning confusion matrix:")
confusion_matrix_cl = confusion_matrix_element(predicted_Y_cl, Y, pred_to_true_cl)

accuracy_cl = accuracy(predicted_Y_cl, Y, pred_to_true_cl)
print(f"Competitive learning training accuracy: {accuracy_cl * 100:.2f}%")

print("\n--- K-means ---")
k_centers, predicted_Y_km = kmeans(X, ws, epochs)
print("Final k-means centers:")
print(f"Center 1: {k_centers[0]}")
print(f"Center 2: {k_centers[1]}")
print(f"Center 3: {k_centers[2]}")

print(f"K-means predicted to True labels mapping:")
pred_to_true_km = mapper(predicted_Y_km, Y)

print("\nTrue | Predicted")
for i in range(6):
    print(f"{Y[i]:<4} | {pred_to_true_km[predicted_Y_km[i]]}")

accuracy_km = accuracy(predicted_Y_km, Y, pred_to_true_km)
print(f"K-means Training accuracy: {accuracy_km * 100:.2f}%")

print(f"K-means Confusion matrix:")
confusion_matrix_km = confusion_matrix_element(predicted_Y_km, Y, pred_to_true_km)

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
axs[0].scatter(X_reduced[:, 0], X_reduced[:, 1], c=[pred_to_true_cl[p] for p in predicted_Y_cl], marker='o')
axs[0].set_title('Competitive Learning Clusters')
axs[1].scatter(X_reduced[:, 0], X_reduced[:, 1], c=[pred_to_true_km[p] for p in predicted_Y_km], marker='o')
axs[1].set_title('K-means Clusters')
plt.show()
# plt.savefig(f'cl_vs_kmeans_LR{eta}.png')