from pyrr.geometric_tests import ray_intersect_aabb
import numpy as np

ray = np.array([[0, 0, 0.999], [0, 0, -1]]).astype('float32')
ray = np.array([[0, 0, 0.999], [0, 0, -1]]).astype('float32')

aabb= np.array([[-1., -1., -1.], [1., 1., 1.]])

print(ray_intersect_aabb(ray, aabb))