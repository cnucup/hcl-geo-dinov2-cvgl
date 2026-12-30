import os
import argparse
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import DistanceMetric

parser = argparse.ArgumentParser(description="Create gps_dict.pkl for CVUSA as in Sample4Geo")
parser.add_argument('--data_folder', default='/content/dataset/cvusa', type=str, help="Path to CVUSA dataset folder")
parser.add_argument('--top_k', default=128, type=int, help="Number of nearest GPS neighbors to store")

if __name__ == '__main__':
    args = parser.parse_args()
    data_folder = args.data_folder
    TOP_K = args.top_k

    train_csv_path = os.path.join(data_folder, 'splits', 'train-19zl.csv')
    df_train = pd.read_csv(train_csv_path, header=None)
    df_train = df_train.rename(columns={0: "sat", 1: "ground", 2: "ground_anno"})
    df_train["idx"] = df_train.sat.map(lambda x: int(x.split("/")[-1].split(".")[0]))

    train_sat_ids = df_train["idx"].values
    print("Length Train Ids:", len(train_sat_ids))

    # Check both split_locations/all.csv and root all.csv
    gps_csv_candidates = [
        os.path.join(data_folder, 'split_locations', 'all.csv'),
        os.path.join(data_folder, 'all.csv'),
    ]
    gps_csv_path = next((p for p in gps_csv_candidates if os.path.exists(p)), None)
    if gps_csv_path is None:
        raise FileNotFoundError(f"Could not find all.csv in {gps_csv_candidates}")

    df_gps = pd.read_csv(gps_csv_path, header=None)
    df_gps = df_gps.rename(columns={0: "sat_lat", 1: "sat_long", 2: "ground_lat", 3: "ground_long", 4: "i_dont_know"})

    gps_coords = {}
    gps_coords_list = []

    for idx in train_sat_ids:
        row = df_gps.iloc[idx - 1]
        coordinates = (float(row["ground_lat"]), float(row["ground_long"]))
        gps_coords[idx] = coordinates
        gps_coords_list.append(coordinates)

    print("Length of gps coords : " + str(len(gps_coords_list)))
    print("Calculation...")

    dist = DistanceMetric.get_metric('haversine')
    dm = dist.pairwise(gps_coords_list, gps_coords_list)
    print("Distance Matrix:", dm.shape)

    dm_torch = torch.from_numpy(dm)
    dm_torch = dm_torch.fill_diagonal_(dm.max())

    values, ids = torch.topk(dm_torch, k=TOP_K, dim=1, largest=False)

    values_near_numpy = values.numpy()
    ids_near_numpy = ids.numpy()

    near_neighbors = dict()
    for i, idx in enumerate(train_sat_ids):
        near_neighbors[idx] = train_sat_ids[ids_near_numpy[i]].tolist()

    out_path = os.path.join(data_folder, "gps_dict.pkl")
    print(f"Saving to {out_path}...")
    with open(out_path, "wb") as f:
        pickle.dump(near_neighbors, f)
    print("Done!")
