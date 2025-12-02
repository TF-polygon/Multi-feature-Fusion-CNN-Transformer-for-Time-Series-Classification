from tsmoothie.smoother import *
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMinMax
from sklearn.cluster import KMeans
from tqdm import tqdm
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

import pandas as pd
import sys

def main(path, window_size):
    data = pd.read_csv(path)
    window_shape = window_size

    smoother = WindowWrapper(LowessSmoother(smooth_fraction=0.6, iterations=1, batch_size=1000), window_shape=window_shape)
    smoother.smooth(data['Close'].values)

    raw_scaled = TimeSeriesScalerMinMax().fit_transform(smoother.Smoother.data)

    inertia_arr = []
    sc_arr = []
    chi_arr = []
    dbi_arr = []
    k_range = range(2, 16)

    progress_bar = tqdm(k_range, desc='Cluserting (K-means) : ')

    for k in progress_bar:
        kmeans = TimeSeriesKMeans(
            n_clusters=k,
            metric='dtw',
            max_iter=10,
            random_state=123,
        )
        kmeans.fit(raw_scaled)
        
        inertia = kmeans.inertia_
        labels = kmeans.labels_


        sc = silhouette_score(raw_scaled.reshape(raw_scaled.shape[0], -1), labels, metric='euclidean')
        chi = calinski_harabasz_score(raw_scaled.reshape(raw_scaled.shape[0], -1), labels)
        dbi = davies_bouldin_score(raw_scaled.reshape(raw_scaled.shape[0], -1), labels)

        print(f'K [{k}/16],   cost : {inertia},   SC : {sc},   CHI : {chi},   DBI : {dbi}')

        inertia_arr.append(inertia)
        sc_arr.append(sc)
        chi_arr.append(chi)
        dbi_arr.append(dbi)

    inertia_arr = np.array(inertia_arr)
    sc_arr = np.array(sc_arr)
    chi_arr = np.array(chi_arr)
    dbi_arr = np.array(dbi_arr)

    print('Inertia')
    print(inertia_arr)
    
    print('Silhouette Coefficient Score')
    print(sc_arr)
    
    print('Calinski Harabasz Index')
    print(chi_arr)

    print('Davies Bouldin Score')
    print(dbi_arr)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python elbow_method.py <path> <window_size>')
    
    else:
        path = str(sys.argv[1])
        window_size = int(sys.argv[2])
        main(path, window_size)