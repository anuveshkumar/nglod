import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch


class PointDataset(Dataset):
    def __init__(self, point_sdf_path):
        print("Loading point cloud")
        points_sdf = np.genfromtxt(point_sdf_path, dtype=np.float32)
        print("Finished loading point cloud")

        ## Note that points are loosing it's precision when converted to tensor
        # Solution, pickle the tensor and load it
        self.coords = torch.from_numpy(points_sdf[:, :3])
        self.sdf = torch.from_numpy(points_sdf[:, -1].reshape(-1, 1))

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        return self.coords[idx], self.sdf[idx]


if __name__ == "__main__":
    train_dataloader = DataLoader(PointDataset(point_sdf_path="Data/sofa.xyz"), batch_size=512, pin_memory=True,
                                  shuffle=True)
    points, sdf = next(iter(train_dataloader))
    print(points.shape)
    print(sdf.shape)
    print(points[0])
    print(sdf[0])
