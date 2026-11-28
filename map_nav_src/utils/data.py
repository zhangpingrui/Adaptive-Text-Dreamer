import os
import json
import networkx as nx
import numpy as np
import lmdb
import msgpack

class ImageFeaturesDB:
    """Read precomputed candidate patches from the NavGPT-2 feature database."""

    def __init__(self, path, feature_size):
        self.feature_size = feature_size
        self.database = lmdb.open(path, readonly=True, lock=False, readahead=False)

    def get_image_feature(self, scan, viewpoint):
        key = f"{scan}_{viewpoint}".encode("ascii")
        with self.database.begin() as transaction:
            packed = transaction.get(key)
        if packed is None:
            raise KeyError(f"No precomputed features for {key.decode('ascii')}")
        unpacked = msgpack.unpackb(packed, raw=True)
        dtype = np.dtype(unpacked[b"type"].decode("ascii"))
        features = np.frombuffer(unpacked[b"data"], dtype=dtype).reshape(unpacked[b"shape"])
        if features.ndim != 3 or features.shape[-1] != self.feature_size:
            raise ValueError(f"Unexpected EVA-CLIP-g feature shape {features.shape} for {key!r}")
        return features


def load_nav_graphs(connectivity_dir, scans):
    ''' Load connectivity graph for each scan '''

    def distance(pose1, pose2):
        ''' Euclidean distance between two graph poses '''
        return ((pose1['pose'][3]-pose2['pose'][3])**2\
          + (pose1['pose'][7]-pose2['pose'][7])**2\
          + (pose1['pose'][11]-pose2['pose'][11])**2)**0.5

    graphs = {}
    for scan in scans:
        with open(os.path.join(connectivity_dir, '%s_connectivity.json' % scan)) as f:
            G = nx.Graph()
            positions = {}
            data = json.load(f)
            for i,item in enumerate(data):
                if item['included']:
                    for j,conn in enumerate(item['unobstructed']):
                        if conn and data[j]['included']:
                            positions[item['image_id']] = np.array([item['pose'][3],
                                    item['pose'][7], item['pose'][11]]);
                            assert data[j]['unobstructed'][i], 'Graph should be undirected'
                            G.add_edge(item['image_id'],data[j]['image_id'],weight=distance(item,data[j]))
            nx.set_node_attributes(G, values=positions, name='position')
            graphs[scan] = G
    return graphs
