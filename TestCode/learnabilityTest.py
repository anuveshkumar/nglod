from model import FCBlock
import torch
import numpy as np


class Node:
    def __init__(self, verts, emb_index, parent_node, level):
        self.parent_pointer = parent_node
        self.child_node_pointers = None
        self.vertices = verts
        self.verts_embedding_pointer = emb_index
        self.bottom_low_corner, self.top_high_corner = verts[0], verts[6]
        self.level = level

    def trilineate_embeddings(self, point_index):
        # figure out all points
        x = points[point_index]
        face_point_left = torch.Tensor([self.bottom_low_corner[0], x[1], x[2]])
        face_point_right = torch.Tensor([self.top_high_corner[0], x[1], x[2]])

        edge_point_left_bottom = torch.Tensor([self.bottom_low_corner[0], self.bottom_low_corner[1], x[2]])
        edge_point_left_top = torch.Tensor([self.bottom_low_corner[0], self.top_high_corner[1], x[2]])

        edge_point_right_bottom = torch.Tensor([self.top_high_corner[0], self.bottom_low_corner[1], x[2]])
        edge_point_right_top = torch.Tensor([self.top_high_corner[0], self.top_high_corner[1], x[2]])
        emb = embeddings[self.verts_embedding_pointer]
        # linear interpolate all points and get embeddings
        # get edge embeddings
        p1, emb1 = self.linear_interpolation_embeddings(self.vertices[0], self.vertices[4], edge_point_left_bottom,
                                                        emb[0], emb[4])
        p2, emb2 = self.linear_interpolation_embeddings(self.vertices[3], self.vertices[7], edge_point_left_top, emb[3],
                                                        emb[7])
        p3, emb3 = self.linear_interpolation_embeddings(self.vertices[2], self.vertices[6], edge_point_right_top,
                                                        emb[2], emb[6])
        p4, emb4 = self.linear_interpolation_embeddings(self.vertices[1], self.vertices[5], edge_point_right_bottom,
                                                        emb[1], emb[5])

        # get face center embeddings
        q1, emb5 = self.linear_interpolation_embeddings(p1, p2, face_point_left, emb1, emb2)
        q2, emb6 = self.linear_interpolation_embeddings(p3, p4, face_point_right, emb3, emb4)

        _, final_embedding = self.linear_interpolation_embeddings(q1, q2, x, emb5, emb6)

        return final_embedding

    def linear_interpolation_embeddings(self, p1, p2, p_dash, emb1, emb2):
        d1 = torch.abs(p1 - p_dash).sum()  # all the lines always align with the coordinate axes
        d2 = torch.abs(p2 - p_dash).sum()
        interpolated_embeddings = (d1 / (d1 + d2)) * emb2 + (d2 / (d1 + d2)) * emb1
        return p_dash, interpolated_embeddings


def get_verts_from_opposite_corners(lower_corner, upper_corner):
    verts_list = list()

    # AAA = np.array([-1, -1, -1])
    # BBB = np.array([1, 1, 1])
    AAA = lower_corner.numpy()
    BBB = upper_corner.numpy()
    verts_list.append(AAA)  # 0
    verts_list.append(np.array([BBB[0], AAA[1], AAA[2]]))  # 1
    verts_list.append(np.array([BBB[0], BBB[1], AAA[2]]))  # 2
    verts_list.append(np.array([AAA[0], BBB[1], AAA[2]]))  # 3

    verts_list.append(np.array([AAA[0], AAA[1], BBB[2]]))  # 4
    verts_list.append(np.array([BBB[0], AAA[1], BBB[2]]))  # 5
    verts_list.append(BBB)  # 6
    verts_list.append(np.array([AAA[0], BBB[1], BBB[2]]))

    return torch.Tensor(verts_list)


# create the root node
AAA = torch.Tensor([-1, -1, -1])
BBB = torch.Tensor([1, 1, 1])
verts = get_verts_from_opposite_corners(AAA, BBB)
# print(verts)
start_node = Node(verts=verts, parent_node=None, level=0, emb_index=0)

# create the "learnable" embedding tensor
embeddings = []
embeddings.append(torch.Tensor(np.random.randn(8, 32)).requires_grad_())
# random  embeddings which do not participate in the forward pass
embeddings.append(torch.Tensor(np.random.randn(8,32)).requires_grad_())

# create one single point, and check preprocessing
# points = np.random.uniform(-1, 1, size=(1, 3))
# print(start_node.trilineate_embeddings(0))


# create the neural network

feature_dim_svo = 32
net = FCBlock(in_features=3 + feature_dim_svo, out_features=1, num_hidden_layers=1, hidden_features=128,
              outermost_linear=True, nonlinearity='relu')

params = embeddings  + list(net.parameters())
optimizer = torch.optim.Adam(params, lr=0.1)

# Do a forward pass
# points = np.random.uniform(-1, 1, size=(1, 3))
emb = []
points = torch.FloatTensor(1000, 3).uniform_(-1, 1)
for point in points:
    emb.append(start_node.trilineate_embeddings(0))

emb = torch.stack(emb)
# print(points)
# print(emb)
net_in = torch.cat((points, emb), dim=1)
print(embeddings)

with torch.no_grad():
    print(net(net_in))

l1Loss = torch.nn.L1Loss()
l2Loss = torch.nn.MSELoss()

for i in range(100):
    emb = []
    for point_id, point in enumerate(points):
        emb.append(start_node.trilineate_embeddings(point_id))
    emb = torch.stack(emb)
    net_in = torch.cat((points, emb), dim=1)

    out = net.forward(net_in)
    loss = l2Loss(out, torch.Tensor([]))
    loss.backward(retain_graph=True)
    optimizer.step()
    optimizer.zero_grad()

print(net.forward(net_in))
print(embeddings)

# FCBlock.fo
