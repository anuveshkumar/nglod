from model import FCBlock
import torch
import mesh_to_sdf
import trimesh
import pickle
from octree import Node
from dataset import PointDataset
from torch.utils.data import DataLoader
import numpy as np
import os
from datetime import datetime
import time

# modify Z to just returns the points and embeddings
def Z(root_node, point_indices, max_level):
    """
    return the point indices and it's corresponding embeddings at a level
    """
    if root_node.level == max_level:
        if len(point_indices) == 0:
            return
        for point_id in point_indices:
            filtered_point_ids.append(point_id)
            temp_node = root_node
            emb = None
            while temp_node is not None:
                level_emb = temp_node.trilineate_embeddings_index(point_id, points, embedding_volume=vertex_embeddings)
                if emb is None:
                    emb = level_emb
                else:
                    emb += level_emb
                temp_node = temp_node.parent_pointer
            point_embs.append(emb)
    else:
        for node in root_node.child_node_pointers:
            points_in, points_out = node.check_occupancy_batch(point_indices, points)
            Z(node, points_in, max_level=max_level)
            point_indices = points_out
            if type(point_indices) == np.int32:
                print('caught ')
            if len(points_out) == 0:
                break


def save_model(model_dict, optimizer, embeddings, loss):
    torch.save({'lod_models': [model_dict[key].state_dict() for key in model_dict.keys()],
                'embeddings': embeddings,
                'optimizer': optimizer.state_dict()
    }, os.path.join(CHECKPOINTS_DIR, f'lod_5_time_{time_stamp}_epoch_{epoch}_loss_{loss}.pth'))
    print("Checkpoint Saved")


def load_model(network_dict=None, optimizer=None, embeddings=None, load_path=None):
    state_dicts = torch.load(load_path)
    if network_dict is not None:
        for i, model_dict in enumerate(state_dicts['lod_models']):
            network_dict[f'lod_{i}'].load_state_dict(model_dict)
    if optimizer is not None:
        optimizer.load_state_dict(state_dicts['optimizer'])
    if embeddings is not None:
        embeddings = state_dicts['embeddings']
    print("Checkpoint Loaded")
    return network_dict, embeddings, optimizer

# Constants
EPOCH = 32
feature_dim_svo = 32
LOD_Max = 5
POOL_SIZE = 500000
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
EPOCHS_TILL_CHECKPOINT = 1
CHECKPOINTS_DIR = 'Checkpoints'
RESUME_TRAINING = False


if __name__ == "__main__":
    ### OCTTREE AND EMBEDDINGS
    # Generate/load an octree and it's embedding list: Solve problem make embedding a dict of vertices and embedding vector
    # as right now we have different embeddings for same vertices in different cubes
    SVO_RNode = pickle.load(open('SVO_EV/octree_5.pkl', 'rb'))
    vertex_embeddings = pickle.load(open("SVO_EV/embedding_volume_5.pkl", 'rb'))


    # vertex_embeddings = [emb.cuda().detach() for emb in vertex_embeddings]
    ### MODEL
    network_dict = {}
    for i in range(LOD_Max + 1):
        network_dict['lod_' + str(i)] = FCBlock(in_features=3 + feature_dim_svo, out_features=1, num_hidden_layers=1,
                                                hidden_features=128,
                                                outermost_linear=True, nonlinearity='relu')

    ### OPTIMIZER AND LOSS FUNCTIONS
    L2_Loss = torch.nn.MSELoss()
    L1_Loss = torch.nn.L1Loss()
    network_params = []
    for key in network_dict.keys():
        network_params += list(network_dict[key].parameters())
    params = network_params + vertex_embeddings
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)

    ### DATALOADER
    train_dataloader = DataLoader(PointDataset(point_sdf_path="Data/sofa.xyz"), batch_size=512, shuffle=True)


    time_stamp = datetime.now().strftime("%d_%m_%H_%M")

    if RESUME_TRAINING:
        load_model(network_dict, optimizer, vertex_embeddings, load_path="")

    loss = 'inf'
    for epoch in range(EPOCH):
        if not epoch % EPOCHS_TILL_CHECKPOINT:
            save_model(network_dict, optimizer, vertex_embeddings, loss)
            torch.save(network_dict['lod_5'].state_dict(), "bla.pth")
        for step, (points, sdf) in enumerate(train_dataloader):
            start_time = time.time()
            optimizer.zero_grad()
            loss = 0
            point_indices = np.array(list(range(len(points))))
            for LOD in range(LOD_Max):
                filtered_point_ids = []
                point_embs = []
                Z(root_node=SVO_RNode, point_indices=point_indices, max_level=LOD)
                filtered_sdfs = sdf[np.array(filtered_point_ids)]
                filtered_points = points[np.array(filtered_point_ids)]
                point_embs = torch.stack(point_embs)
                net_in = torch.cat((filtered_points, point_embs), dim=1)

                out = network_dict['lod_' + str(LOD)].forward(net_in)
                loss += L2_Loss(out, filtered_sdfs)

            loss = loss / LOD_Max

            print(f"epoch: {epoch} iteration: {step} loss: {loss} iter_time: {time.time() - start_time}")
            loss.backward(retain_graph=True)
            optimizer.step()


