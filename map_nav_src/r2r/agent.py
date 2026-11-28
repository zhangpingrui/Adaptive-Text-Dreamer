import math

import numpy as np
import torch

from models.atd_encoder import NUM_QUERY_TOKENS
from models.graph_utils import GraphMap
from models.NavGPT_model import NavATDGPT
from models.ops import gen_seq_masks, pad_tensors_wgrad

from .agent_base import ATDSeq2SeqAgent
from .prompt_template import NavGPT_PROMPT


class GMapNavATDAgent(ATDSeq2SeqAgent):
    def _build_model(self, args):
        self.NavATDGPT = NavATDGPT(args).to(self.device)
        self.scanvp_cands = {}

    def _candidate_prompt(self, angles):
        image_tokens = "[IMG]" + "<image>" * NUM_QUERY_TOKENS + "[/IMG]"
        candidates = {}
        for index, heading in enumerate(np.rad2deg(angles[:, 0])):
            if -45 <= heading <= 45:
                direction = "front"
            elif 45 < heading <= 135:
                direction = "right"
            elif -135 <= heading < -45:
                direction = "left"
            else:
                direction = "rear"
            candidates[f"Candidate {index}, facing {heading:.2f} degrees, {direction}"] = image_tokens
        return str(candidates)

    def _view_inputs(self, observations, graphs):
        view_batches, locations, view_lengths, candidate_ids = [], [], [], []
        qformer_inputs, prompts = [], []
        for observation, graph in zip(observations, graphs):
            candidates = observation["candidate"]
            ids = [candidate["viewpointId"] for candidate in candidates]
            patches = np.stack([candidate["feature"] for candidate in candidates])
            viewpoint, heading, elevation = (observation[key] for key in ("viewpoint", "heading", "elevation"))
            angles, candidate_locations = graph.get_pos_fts(viewpoint, ids, heading, elevation)
            _, start_location = graph.get_pos_fts(viewpoint, [graph.start_vp], heading, elevation)

            relative_locations = np.empty((len(ids), 14), dtype=np.float32)
            relative_locations[:, :7] = start_location
            relative_locations[:, 7:] = candidate_locations
            locations.append(torch.from_numpy(relative_locations))
            view_batches.append(torch.from_numpy(patches))
            view_lengths.append(len(ids))
            candidate_ids.append(ids)

            instruction = observation["instruction"]
            qformer_inputs.extend([instruction] * len(ids))
            prompts.append(NavGPT_PROMPT.replace("{instruction}", instruction).replace(
                "{candidate}", self._candidate_prompt(angles),
            ))
        return (
            torch.cat(view_batches).to(self.device),
            pad_tensors_wgrad(locations).to(self.device),
            torch.tensor(view_lengths, device=self.device),
            candidate_ids, qformer_inputs, prompts,
        )

    def _graph_inputs(self, observations, graphs):
        viewpoints, embeddings, step_ids, positions, visited_masks, distances = [], [], [], [], [], []
        no_actions = []
        for observation, graph in zip(observations, graphs):
            visited = [vp for vp in graph.node_positions if graph.graph.visited(vp)]
            unvisited = [vp for vp in graph.node_positions if not graph.graph.visited(vp)]
            ids = [None, *visited, *unvisited]
            views = [graph.get_node_embed(vp) for vp in ids[1:]]
            embeddings.append(torch.stack([torch.zeros_like(views[0]), *views]))
            step_ids.append(torch.tensor([graph.node_step_ids.get(vp, 0) for vp in ids]))
            _, pos = graph.get_pos_fts(
                observation["viewpoint"], ids, observation["heading"], observation["elevation"],
            )
            positions.append(torch.from_numpy(pos))
            visited_masks.append(torch.tensor([False] + [True] * len(visited) + [False] * len(unvisited)))
            pair_distances = torch.zeros(len(ids), len(ids))
            for i in range(1, len(ids)):
                for j in range(i + 1, len(ids)):
                    distance = graph.graph.distance(ids[i], ids[j])
                    pair_distances[i, j] = pair_distances[j, i] = distance
            distances.append(pair_distances)
            viewpoints.append(ids)
            no_actions.append(not unvisited)

        lengths = torch.tensor([len(ids) for ids in viewpoints], device=self.device)
        max_views = max(map(len, viewpoints))
        pair_distances = torch.zeros(len(graphs), max_views, max_views)
        for index, matrix in enumerate(distances):
            size = matrix.size(0)
            pair_distances[index, :size, :size] = matrix

        return {
            "gmap_img_embeds": pad_tensors_wgrad(embeddings),
            "gmap_step_ids": pad_tensors_wgrad(step_ids).to(self.device),
            "gmap_pos_fts": pad_tensors_wgrad(positions).to(self.device),
            "gmap_visited_masks": pad_tensors_wgrad(visited_masks).to(self.device),
            "gmap_pair_dists": pair_distances.to(self.device),
            "gmap_masks": gen_seq_masks(lengths),
        }, viewpoints, no_actions

    def _teacher_action(self, observations, viewpoints, ended, visited_masks, step):
        actions = []
        for index, observation in enumerate(observations):
            path = observation["gt_path"]
            current = observation["viewpoint"]
            ids = viewpoints[index]
            if ended[index]:
                action = self.args.ignoreid
            elif self.feedback == "teacher":
                if current != path[step]:
                    raise RuntimeError("Teacher-forced rollout diverged from its reference trajectory.")
                if step == len(path) - 1:
                    action = 0
                else:
                    target = path[step + 1]
                    action = ids.index(target) if target in ids else self.args.ignoreid
            elif current == path[-1]:
                action = 0
            else:
                distances = self.env.shortest_distances[observation["scan"]]
                options = (
                    j for j in range(1, len(ids)) if not visited_masks[index, j]
                )
                action = min(
                    options, key=lambda j: distances[current][ids[j]] + distances[ids[j]][path[-1]],
                    default=self.args.ignoreid,
                )
            actions.append(action)
        return torch.tensor(actions, device=self.device)

    def _move(self, index, observation, graph, trajectory, viewpoint):
        current = observation["viewpoint"]
        path = graph.graph.path(current, viewpoint)
        previous = path[-2] if len(path) > 1 else current
        scan = observation["scan"]
        view_index = self.scanvp_cands[scan, previous][viewpoint]
        heading = (view_index % 12) * math.radians(30)
        elevation = (view_index // 12 - 1) * math.radians(30)
        self.env.env.sims[index].newEpisode([scan], [viewpoint], [heading], [elevation])
        trajectory["path"].append(path)

    def _update_candidates(self, observations):
        for observation in observations:
            key = (observation["scan"], observation["viewpoint"])
            self.scanvp_cands[key] = {
                candidate["viewpointId"]: candidate["pointId"] for candidate in observation["candidate"]
            }

    def rollout(self, model, train_ml=None):
        observations = self.env.reset()
        graphs = [GraphMap(observation["viewpoint"]) for observation in observations]
        trajectories = [
            {"instr_id": observation["instr_id"], "path": [[observation["viewpoint"]]]}
            for observation in observations
        ]
        self._update_candidates(observations)
        for graph, observation in zip(graphs, observations):
            graph.update_graph(observation)

        ended = [False] * len(graphs)
        loss = 0.
        for step in range(self.args.max_action_steps):
            patches, positions, lengths, candidates, qformer_inputs, prompts = self._view_inputs(observations, graphs)
            state = model.state_llm(patches, qformer_inputs, prompts)
            imagination = model.imagine_llm(patches, qformer_inputs, prompts)
            views, view_mask = model.img_embeddings(imagination["view_embeds"], positions, lengths)
            panorama = (views * view_mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1)

            for index, (graph, observation) in enumerate(zip(graphs, observations)):
                if ended[index]:
                    continue
                current = observation["viewpoint"]
                graph.node_step_ids[current] = step + 1
                graph.update_node_embed(current, panorama[index], rewrite=True)
                for offset, viewpoint in enumerate(candidates[index]):
                    if not graph.graph.visited(viewpoint):
                        graph.update_node_embed(viewpoint, views[index, offset])

            graph_inputs, viewpoints, no_actions = self._graph_inputs(observations, graphs)
            logits = model.policy(
                graph_inputs, state["instruct_text_embeds"], imagination["instruct_text_embeds"],
                imagination["instruct_text_masks"],
            )
            probabilities = logits.detach().softmax(1)
            for index, (graph, observation) in enumerate(zip(graphs, observations)):
                if not ended[index]:
                    graph.node_stop_scores[observation["viewpoint"]] = probabilities[index, 0].item()

            if train_ml is not None:
                targets = self._teacher_action(
                    observations, viewpoints, ended, graph_inputs["gmap_visited_masks"], step,
                )
                target_logits = logits.gather(1, targets.clamp_min(0).unsqueeze(1)).squeeze(1)
                loss_targets = targets.masked_fill(~torch.isfinite(target_logits), self.args.ignoreid)
                step_loss = self.criterion(logits, loss_targets)
                if not torch.isfinite(step_loss):
                    raise RuntimeError(f"Non-finite navigation loss at rollout step {step}")
                loss = loss + step_loss * train_ml / len(graphs)

            if self.feedback == "teacher":
                actions = targets.tolist()
            elif self.feedback == "sample":
                actions = torch.distributions.Categorical(probabilities).sample().tolist()
            else:
                actions = probabilities.argmax(1).tolist()

            for index, (graph, observation, trajectory) in enumerate(zip(graphs, observations, trajectories)):
                if ended[index]:
                    continue
                current = observation["viewpoint"]
                at_goal = actions[index] == 0 if self.feedback == "argmax" else current == observation["gt_path"][-1]
                stop = (at_goal or no_actions[index] or step == self.args.max_action_steps - 1
                        or actions[index] == self.args.ignoreid)
                if stop:
                    best = max(graph.node_stop_scores, key=graph.node_stop_scores.get)
                    if best != current:
                        trajectory["path"].append(graph.graph.path(current, best))
                    ended[index] = True
                else:
                    viewpoint = viewpoints[index][actions[index]]
                    if viewpoint is None:
                        ended[index] = True
                    else:
                        self._move(index, observation, graph, trajectory, viewpoint)

            if all(ended):
                break
            observations = self.env._get_obs()
            self._update_candidates(observations)
            for index, (graph, observation) in enumerate(zip(graphs, observations)):
                if not ended[index]:
                    graph.update_graph(observation)

        return trajectories, loss
