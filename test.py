from train import load_model
from model import FCBlock
from train import load_model
from octree import Node
import pickle
import sdf_mesh

LOD_Max = 0
feature_dim_svo = 32
network_dict = {}
embedding_volume = []


for i in range(LOD_Max + 1):
    network_dict['lod_' + str(i)] = FCBlock(in_features=3 + feature_dim_svo, out_features=1, num_hidden_layers=1,
                                            hidden_features=128,
                                            outermost_linear=True, nonlinearity='relu').eval()

load_path = "Checkpoints/lod_0_time_14_03_11_20_epoch_2_loss_0.0006968030938878655.pth"
network_dict, embedding_volume, _ = load_model(network_dict=network_dict, embeddings=embedding_volume,
                                               load_path=load_path)

SVO_RNode = pickle.load(open('SVO_EV/octree_5.pkl', 'rb'))

sdf_mesh.create_mesh(decoder=network_dict, filename='test_statue', N=32, return_mesh=False, all_levels=False,
                     embedding_volume=embedding_volume, SVO_RNode=SVO_RNode, max_level=LOD_Max)
