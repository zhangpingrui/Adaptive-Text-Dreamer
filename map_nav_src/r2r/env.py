import json
import math
import random
from collections import defaultdict

import MatterSim
import networkx as nx
import numpy as np

from r2r.eval_utils import cal_cls, cal_dtw
from utils.data import load_nav_graphs

ERROR_MARGIN = 3.0


class EnvBatch(object):
    ''' A simple wrapper for a batch of MatterSim environments,
        using discretized viewpoints and pretrained features '''

    def __init__(self, connectivity_dir, scan_data_dir=None, feat_db=None, batch_size=100):
        """
        1. Load pretrained image feature
        2. Init the Simulator.
        :param feat_db: The name of file stored the feature.
        :param batch_size:  Used to create the simulator list.
        """
        self.feat_db = feat_db
        self.image_w = 640
        self.image_h = 480
        self.vfov = 60

        self.sims = []
        for i in range(batch_size):
            sim = MatterSim.Simulator()
            if scan_data_dir:
                sim.setDatasetPath(scan_data_dir)
            sim.setNavGraphPath(connectivity_dir)
            sim.setRenderingEnabled(False)
            sim.setDiscretizedViewingAngles(True)   # Set increment/decrement to 30 degree. (otherwise by radians)
            sim.setCameraResolution(self.image_w, self.image_h)
            sim.setCameraVFOV(math.radians(self.vfov))
            sim.setBatchSize(1)
            sim.initialize()
            self.sims.append(sim)

    def _make_id(self, scanId, viewpointId):
        return scanId + '_' + viewpointId

    def newEpisodes(self, scanIds, viewpointIds, headings):
        for i, (scanId, viewpointId, heading) in enumerate(zip(scanIds, viewpointIds, headings)):
            self.sims[i].newEpisode([scanId], [viewpointId], [heading], [0])

    def getStates(self):
        """
        Get list of states augmented with precomputed image features. rgb field will be empty.
        Agent's current view [0-35] (set only when viewing angles are discretized)
            [0-11] looking down, [12-23] looking at horizon, [24-35] looking up
        :return: [ ((36, 2048), sim_state) ] * batch_size
        """
        feature_states = []
        for i, sim in enumerate(self.sims):
            state = sim.getState()[0]

            feature = self.feat_db.get_image_feature(state.scanId, state.location.viewpointId)
            feature_states.append((feature, state))
        return feature_states

    def makeActions(self, actions):
        ''' Take an action using the full state dependent action interface (with batched input).
            Every action element should be an (index, heading, elevation) tuple. '''
        for i, (index, heading, elevation) in enumerate(actions):
            self.sims[i].makeAction([index], [heading], [elevation])


class NavigationData:
    def __init__(self, connectivity_dir, candidate_file):
        self.connectivity_dir = connectivity_dir
        with candidate_file.open() as file:
            self.candidates = json.load(file)
        self.shortest_paths = {}
        self.shortest_distances = {}

    def load_scans(self, scans):
        missing = set(scans).difference(self.shortest_distances)
        for scan, graph in load_nav_graphs(self.connectivity_dir, sorted(missing)).items():
            self.shortest_paths[scan] = dict(nx.all_pairs_dijkstra_path(graph))
            self.shortest_distances[scan] = dict(nx.all_pairs_dijkstra_path_length(graph))


class R2RNavBatch:
    """Discrete navigation with precomputed candidate features."""

    def __init__(
        self, view_db, instr_data, navigation, batch_size=2, angle_feat_size=4,
        seed=0, name=None, sel_data_idxs=None, obj2vps=None,
    ):
        self.batch_size = batch_size
        self.angle_feat_size = angle_feat_size
        self.name = name
        self.obj2vps = obj2vps
        self.gt_trajs = {
            item["instr_id"]: (item["scan"], item["path"], item.get("objId"))
            for item in instr_data
        } if name not in {"train", "aug"} else {}

        self.data = list(instr_data)
        if sel_data_idxs is not None:
            rank, world_size = sel_data_idxs
            self.data = instr_data[rank::world_size]

        self.rng = random.Random(seed)
        self.rng.shuffle(self.data)
        self.ix = 0
        navigation.load_scans(item["scan"] for item in instr_data)
        self.shortest_paths = navigation.shortest_paths
        self.shortest_distances = navigation.shortest_distances
        self.candidates_dict = navigation.candidates
        self.env = EnvBatch(str(navigation.connectivity_dir), feat_db=view_db, batch_size=batch_size)
        print(f"Loaded {len(self.data)} instructions for {name}", flush=True)

    def size(self):
        return len(self.data)

    def _next_minibatch(self):
        batch = []
        while len(batch) < self.batch_size:
            if self.ix == self.size():
                self.rng.shuffle(self.data)
                self.ix = 0
            items = self.data[self.ix:self.ix + self.batch_size - len(batch)]
            batch.extend(items)
            self.ix += len(items)
        self.batch = batch

    def reset_epoch(self):
        self.ix = 0

    def make_candidate(self, feature, scanId, viewpointId, viewId):
        '''
        Make candidate list for the current state.
        The candidate list is formed from the pre-computed candidate dictionary:
        {
            'long_id': {
                'viewpointId': [pointId, featureId, distance, heading, elevation, position],
                ...
        }
        '''

        base_heading = (viewId % 12) * math.radians(30)
        base_elevation = (viewId // 12 - 1) * math.radians(30)

        long_id = "%s_%s" % (scanId, viewpointId)

        candidate = self.candidates_dict[long_id]
        candidate_new = []
        for key, value in candidate.items():
            c_new = {
                'heading' : value[3] - base_heading,
                'elevation' : value[4] - base_elevation,
                'normalized_heading': value[3],
                'normalized_elevation': value[4],
                'scanId': scanId,
                'viewpointId': key,
                'pointId': value[0],
                'distance': value[2],
                'feature': feature[value[1]],
                'position': tuple(value[5]),
            }
            candidate_new.append(c_new)
        return candidate_new

    def _get_obs(self):
        obs = []
        for i, (feature, state) in enumerate(self.env.getStates()):
            item = self.batch[i]

            # Full features
            candidate = self.make_candidate(feature, state.scanId, state.location.viewpointId, state.viewIndex)

            ob = {
                'instr_id' : item['instr_id'],
                'scan' : state.scanId,
                'viewpoint' : state.location.viewpointId,
                'viewIndex' : state.viewIndex,
                'position': (state.location.x, state.location.y, state.location.z),
                'heading' : state.heading,
                'elevation' : state.elevation,
                'feature' : feature,
                'candidate': candidate,
                'navigableLocations' : state.navigableLocations,
                'instruction': item['instruction'],
                'gt_path': item['path'],
            }
            obs.append(ob)
        return obs

    def reset(self):
        ''' Load a new minibatch / episodes. '''
        self._next_minibatch()

        scanIds = [item['scan'] for item in self.batch]
        viewpointIds = [item['path'][0] for item in self.batch]
        headings = [item['heading'] for item in self.batch]
        self.env.newEpisodes(scanIds, viewpointIds, headings)
        return self._get_obs()

    def step(self, actions):
        ''' Take action (same interface as makeActions) '''
        self.env.makeActions(actions)
        return self._get_obs()


    ############### Nav Evaluation ###############
    def _get_nearest(self, shortest_distances, goal_id, path):
        near_id = path[0]
        near_d = shortest_distances[near_id][goal_id]
        for item in path:
            d = shortest_distances[item][goal_id]
            if d < near_d:
                near_id = item
                near_d = d
        return near_id

    def _eval_item(self, scan, pred_path, gt_path, gt_objid):
        distances = self.shortest_distances[scan]
        path = [viewpoint for segment in pred_path for viewpoint in segment]
        if gt_path[0] != path[0]:
            raise ValueError("Predictions must begin at the annotated start viewpoint")

        goal = gt_path[-1]
        nav_error = distances[path[-1]][goal]
        oracle_error = min(distances[viewpoint][goal] for viewpoint in path)
        trajectory_length = sum(distances[a][b] for a, b in zip(path, path[1:]))
        reference_length = sum(distances[a][b] for a, b in zip(gt_path, gt_path[1:]))
        if self.obj2vps is not None:
            targets = set(self.obj2vps[f"{scan}_{gt_objid}"])
            success = float(path[-1] in targets)
            oracle_success = float(any(viewpoint in targets for viewpoint in path))
        else:
            success = float(nav_error < ERROR_MARGIN)
            oracle_success = float(oracle_error < ERROR_MARGIN)
        dtw = cal_dtw(distances, path, gt_path, success, ERROR_MARGIN)
        return {
            "action_steps": len(pred_path) - 1,
            "steps": len(path) - 1,
            "lengths": trajectory_length,
            "nav_error": nav_error,
            "oracle_error": oracle_error,
            "sr": success * 100,
            "oracle_sr": oracle_success * 100,
            "spl": success * reference_length / max(trajectory_length, reference_length, 0.01) * 100,
            "nDTW": dtw["nDTW"] * 100,
            "SDTW": dtw["SDTW"] * 100,
            "CLS": cal_cls(distances, path, gt_path, ERROR_MARGIN) * 100,
        }

    def eval_metrics(self, predictions):
        metrics = defaultdict(list)
        for prediction in predictions:
            scan, gt_path, objid = self.gt_trajs[prediction["instr_id"]]
            scores = self._eval_item(scan, prediction["trajectory"], gt_path, objid)
            for metric, value in scores.items():
                metrics[metric].append(value)
        if not metrics:
            raise ValueError(f"No predictions for {self.name}")
        return {metric: float(np.mean(values)) for metric, values in metrics.items()}, metrics
