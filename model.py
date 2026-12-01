"""
Clustering from Scratch in NumPy: HAC, K-Means++, Medoids, GMMs and Spectral Cuts

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - pairwise_distances
import numpy as np


def pairwise_distances(X, metric="euclidean"):
    # TODO: Return the (N, N) matrix of dissimilarities between the rows of X for
    #       metric in "euclidean", "sqeuclidean", "cityblock", "correlation".
    #       Symmetric, zero diagonal, no negative entries; ValueError for anything else.
    if metric == "sqeuclidean" : 
        return ((X[:,None]-X[None, :])**2).sum(axis=-1)
    if metric == "euclidean" : 
        return np.sqrt(((X[:,None]-X[None, :])**2).sum(axis=-1))
    if metric == "cityblock" : 
        return np.sum(abs(X[:, None]-X[None, :]) , axis=-1)
    if metric == "correlation" : 
        X_tilde = X - np.mean(X, axis=-1, keepdims=True)
        var_x = np.var(X, axis=-1, ddof = 0)
        den = var_x[:,None]*var_x[None, :]
        return (1-np.mean(X_tilde[:, None]*X_tilde[None, :], axis=-1)/np.sqrt(den))
    else  : 
        raise ValueError

# Step 2 - contingency_table
import numpy as np


def contingency_table(labels_pred, labels_true):
    # TODO: Return the integer table N with N[i, j] = number of objects in the i-th predicted
    #       cluster and the j-th true class (distinct labels taken in sorted order).
    labels_pred , rows = np.unique(labels_pred, return_inverse=True)
    labels_true , cols = np.unique(labels_true, return_inverse=True)


    output = np.zeros((labels_pred.shape[0], labels_true.shape[0]), dtype=int)

    np.add.at(output, (rows, cols),1)

    return output

# Step 10 - kmeans_lloyd
import numpy as np


def assign_clusters(X, mu):
    # TODO: Return (z, J): the index of the nearest centre for every row, and the total distortion.
    #  z (N , )
    # J  = distance from his center
    # compute the distance with the clusters 
    distance = np.sum((X[:,None,:]-mu[None, :,:])**2, axis=-1) #(N,k)
    centers = np.argmin(distance, axis=-1) #(N,)
    j = np.sum(distance[np.arange(X.shape[0]),centers])
    z = centers
    return z, float(j)



def kmeans_lloyd(X, mu0, max_iter=100):
    # TODO: Alternate assignment and mean update, appending J to history after every assignment.
    #       Stop when z repeats. Empty clusters keep their old centre. Return (mu, z, history).

    history = []
    num_clusters = mu0.shape[0]
    z = None
    for _ in range(max_iter) : 
        previous_z = z.copy() if z is not None else None

        z, distorsion = assign_clusters(X, mu0)
        history.append(distorsion)
        if np.array_equal(previous_z,z) : 
            break

        #update the centers 
        new_mu = mu0.copy()
        for k in range(num_clusters) : 
            index= (z==k)
            if sum(index)!=0 : 
                new_mu[k] = np.mean(X[index], axis=0)

        mu0 = new_mu
        
    else:
        # max_iter reached: recompute assignments
        z, distortion = assign_clusters(X, mu0)
        history.append(distortion)

    return mu0, z, history

# Step 11 - kmeanspp_init
import numpy as np


def kmeanspp_init(X, K, rng):
    # TODO: First centre: X[rng.integers(N)]. Each later centre: X[rng.choice(N, p=D2 / D2.sum())]
    #       where D2 holds squared distances to the nearest centre so far.
    #       If D2 is all zero, use rng.integers(N) for that centre.
    # start with a random center 
    # iterate and select the next centers 

    centers = np.empty((K,X.shape[1]), dtype=float)
    #initialisation 
    centers[0]  = X[rng.integers(X.shape[0])]

    D2 = np.sum((X-centers[0])**2 , axis=-1) #(N,)

    for c in range(1,K) : 
        total = np.sum(D2)
        if total==0 : 
            centers[c] = X[rng.integers(X.shape[0])]
        else : 
            #we sample randomly 
            centers[c] = X[rng.choice(X.shape[0] , p = D2/total)]

        new_distance = np.sum((X-centers[c])**2 , axis=-1)


        D2 = np.minimum(D2, new_distance)


    return centers

