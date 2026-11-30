import argparse
import functools
import json
import math
import os
import sys
import threading
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")

from typing import Any, NamedTuple

import numpy as np

default_ladder = "1,8,16,32,64,128,256,512"
n_actions, n_planes = 4672, 119


def log(*parts):
    print("info string", *parts, flush=True) if _UCI_LOG else None
    print(*parts, file=sys.stderr, flush=True)


_UCI_LOG = False


class PUCTTree(NamedTuple):
    node_visits: Any
    node_vsum: Any
    node_raw_v: Any
    node_term: Any
    child_act: Any
    child_prior: Any
    child_valid: Any
    child_idx: Any
    child_visits: Any
    child_vsum: Any
    node_emb: Any
    next_id: Any


class SelectCarry(NamedTuple):
    vloss: Any
    path_u: Any
    path_slot: Any
    path_len: Any
    leaf_par: Any
    leaf_slot: Any
    leaf_nid: Any
    is_expand: Any
    is_term: Any


class Descent(NamedTuple):
    node: Any
    depth: Any
    path_u: Any
    path_slot: Any
    done: Any
    parent: Any
    slot: Any
    leaf_nid: Any
    hit_unexpanded: Any


class Engine:
    def __init__(self, net_path, arch_path, ladder, m_max, cache_dir, fp16=False, batched=False, value_scale=1.0, maxvisit_init=50.0, search_mode="gumbel", puct_batch=16, c_puct=1.75, c_puct_base=19652.0, fpu_reduction=0.25):
        import jax
        import jax.numpy as jnp
        import mctx
        import pgx
        from flax import nnx
        from mctx._src import action_selection, seq_halving
        from mctx._src import search as mctx_search
        from mctx._src.policies import _mask_invalid_actions
        from pgx._src.games.chess import TO_PLANE
        from pgx.experimental.chess import from_fen

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", cache_dir)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        self.jax, self.jnp, self.from_fen = jax, jnp, from_fen
        self.fp16 = fp16

        arch = json.load(open(arch_path))
        channels, bottleneck, n_blocks, se_ratio = arch["CH"], arch["BOT"], arch["BLOCKS"], arch.get("SE_R", 8)

        Conv = functools.partial(nnx.Conv, dtype=jnp.float16) if fp16 else nnx.Conv

        # module attribute names (fc1, c1, stem_n, p_c1, ...) are the parameter keys in the saved .npz files
        class SE(nnx.Module):
            def __init__(self, width, ratio=se_ratio, *, rngs):
                self.fc1 = nnx.Linear(width, width // ratio, rngs=rngs)
                self.fc2 = nnx.Linear(width // ratio, 2 * width, kernel_init=nnx.initializers.zeros, bias_init=nnx.initializers.zeros, rngs=rngs)

            def __call__(self, features):
                gates = self.fc2(nnx.relu(self.fc1(features.mean(axis=(1, 2)))))
                scale, bias = jnp.split(gates, 2, axis=-1)
                return features * (2.0 * nnx.sigmoid(scale))[:, None, None, :] + bias[:, None, None, :]

        class Block(nnx.Module):
            def __init__(self, width, inner, *, rngs):
                self.c1 = Conv(width, inner, (1, 1), use_bias=False, rngs=rngs)
                self.n1 = nnx.LayerNorm(inner, rngs=rngs)
                self.c2 = Conv(inner, inner, (3, 3), padding="SAME", use_bias=False, rngs=rngs)
                self.n2 = nnx.LayerNorm(inner, rngs=rngs)
                self.c3 = Conv(inner, width, (1, 1), use_bias=False, rngs=rngs)
                self.n3 = nnx.LayerNorm(width, rngs=rngs)
                self.se = SE(width, rngs=rngs)

            def __call__(self, features):
                hidden = nnx.relu(self.n1(self.c1(features)))
                hidden = nnx.relu(self.n2(self.c2(hidden)))
                return nnx.relu(features + self.se(self.n3(self.c3(hidden))))

        class AZNet(nnx.Module):
            def __init__(self, *, rngs):
                self.stem = Conv(n_planes, channels, (3, 3), padding="SAME", use_bias=False, rngs=rngs)
                self.stem_n = nnx.LayerNorm(channels, rngs=rngs)
                self.blocks = nnx.List([Block(channels, bottleneck, rngs=rngs) for _ in range(n_blocks)])
                self.p_c1 = Conv(channels, channels, (3, 3), padding="SAME", use_bias=False, rngs=rngs)
                self.p_n = nnx.LayerNorm(channels, rngs=rngs)
                self.p_c2 = Conv(channels, 73, (1, 1), rngs=rngs)
                self.v_c = Conv(channels, 32, (1, 1), use_bias=False, rngs=rngs)
                self.v_n = nnx.LayerNorm(32, rngs=rngs)
                self.v_f1 = nnx.Linear(32 * 64, 128, rngs=rngs)
                self.v_f2 = nnx.Linear(128, 3, rngs=rngs)
                self.m_c = Conv(channels, 8, (1, 1), use_bias=False, rngs=rngs)
                self.m_n = nnx.LayerNorm(8, rngs=rngs)
                self.m_f1 = nnx.Linear(8 * 64, 64, rngs=rngs)
                self.m_f2 = nnx.Linear(64, 1, rngs=rngs)

            def __call__(self, obs):
                features = nnx.relu(self.stem_n(self.stem(obs.astype(jnp.float32))))
                for block in self.blocks:
                    features = block(features)
                policy = self.p_c2(nnx.relu(self.p_n(self.p_c1(features)))).astype(jnp.float32)
                logits = jnp.flip(policy.transpose(0, 2, 1, 3), axis=2).reshape(policy.shape[0], n_actions)
                value_features = nnx.relu(self.v_n(self.v_c(features))).reshape(features.shape[0], -1)
                ml_features = nnx.relu(self.m_n(self.m_c(features))).reshape(features.shape[0], -1)
                return (logits, self.v_f2(nnx.relu(self.v_f1(value_features))), nnx.softplus(self.m_f2(nnx.relu(self.m_f1(ml_features)))).squeeze(-1))

        def pathstr(path):
            parts = []
            for entry in path:
                for attr in ("key", "name", "idx"):
                    if hasattr(entry, attr):
                        parts.append(str(getattr(entry, attr)))
                        break
                else:
                    parts.append(str(entry))
            return "/".join(parts)

        graphdef, template = nnx.split(AZNet(rngs=nnx.Rngs(0)))
        paths = [pathstr(path) for path, _ in jax.tree_util.tree_flatten_with_path(template)[0]]
        weights = np.load(net_path)
        missing = [path for path in paths if path not in weights]
        if missing:
            raise SystemExit(f"architecture mismatch: {len(missing)} parameters missing, e.g. {missing[:3]}")
        self.params = jax.tree.unflatten(jax.tree.structure(template), [jnp.asarray(weights[path]) for path in paths])
        self.n_params = int(sum(leaf.size for leaf in jax.tree.leaves(self.params)))
        if "params" in arch and arch["params"] != self.n_params:
            raise SystemExit(f"arch.json says {arch['params']} params, net has {self.n_params}")
        if fp16:
            self.params = jax.tree.map(lambda leaf: leaf.astype(jnp.float16) if leaf.ndim == 4 else leaf, self.params)

        env = pgx.make("chess")
        game = env.game
        self.env = env

        def fast_step(state, action):
            board = game.step(state._x, action)
            terminal = game.is_terminal(board)
            mask = jnp.where(terminal, jnp.ones_like(board.legal_action_mask), board.legal_action_mask)
            obs, rewards, player = game.observe(board, board.color), game.rewards(board)[state._player_order], state._player_order[board.color]
            return state.replace(_x=board, observation=obs, legal_action_mask=mask, terminated=terminal, rewards=rewards, current_player=player, _step_count=state._step_count + 1)

        def forward(params, obs):
            return nnx.merge(graphdef, params)(obs)

        def strip_obs(states):
            n_states = states.terminated.shape[0]
            return states.replace(observation=jnp.zeros((n_states, 0), jnp.uint8))

        def wdl_to_value(wdl_logits):
            probs = jax.nn.softmax(wdl_logits, -1)
            return probs[:, 0] - probs[:, 2]

        def root_fn(params, states):
            logits, wdl, _ = forward(params, states.observation)
            return mctx.RootFnOutput(prior_logits=logits, value=wdl_to_value(wdl), embedding=strip_obs(states))

        def recurrent_fn(params, rng_key, actions, states):
            del rng_key
            mover = states.current_player
            states = jax.vmap(fast_step)(states, actions)
            logits, wdl, _ = forward(params, states.observation)
            n_states = states.terminated.shape[0]
            reward, discount = states.rewards[jnp.arange(n_states), mover], jnp.where(states.terminated, 0.0, -1.0).astype(jnp.float32)
            prior, value = jnp.where(states.legal_action_mask, logits, -jnp.inf), jnp.where(states.terminated, 0.0, wdl_to_value(wdl))
            return mctx.RecurrentFnOutput(reward=reward, discount=discount, prior_logits=prior, value=value), strip_obs(states)

        qtransform = functools.partial(mctx.qtransform_completed_by_mix_value, value_scale=value_scale, maxvisit_init=maxvisit_init)

        def gumbel_search(params, states, key, sims, considered):
            root, invalid = root_fn(params, states), ~states.legal_action_mask
            out = mctx.gumbel_muzero_policy(params, key, root, recurrent_fn, sims, invalid_actions=invalid, max_num_considered_actions=considered, gumbel_scale=0.0, qtransform=qtransform)
            return out.action, out.search_tree.summary().value

        def policy_only(params, states, legal):
            logits, wdl, _ = forward(params, states.observation)
            return jnp.argmax(jnp.where(legal, logits, -jnp.inf), -1), wdl_to_value(wdl)

        interior_select = functools.partial(action_selection.gumbel_muzero_interior_action_selection, qtransform=qtransform)
        root_select = lambda key, tree, node: interior_select(key, tree, node, 0)
        select_fn = action_selection.switching_action_selection_wrapper(root_action_selection_fn=root_select, interior_action_selection_fn=interior_select)

        def schedule(sims, considered):
            visit_table = np.zeros((considered + 1, sims), np.int32)
            max_visits = np.zeros(considered + 1, np.int32)
            for n_considered in range(1, considered + 1):
                visits_seq = seq_halving.get_sequence_of_considered_visits(n_considered, sims)
                visit_table[n_considered, : len(visits_seq)] = visits_seq
                if n_considered >= 2:
                    max_visits[n_considered] = max(visits_seq)
            return visit_table, max_visits

        self._schedule = schedule

        def backward(tree, leaf):
            n_lanes, n_nodes = tree.node_visits.shape
            lanes = jnp.arange(n_lanes)
            root_idx = mctx_search.Tree.ROOT_INDEX
            zeros = lambda dtype: jnp.zeros((n_lanes, n_nodes), dtype)
            leaf = leaf.astype(jnp.int32)
            leaf_value = tree.node_values[lanes, leaf]
            carry0 = (jnp.int32(0), leaf, leaf_value, leaf_value, jnp.full((n_lanes, n_nodes), n_nodes, jnp.int32), zeros(jnp.int32), zeros(leaf_value.dtype), zeros(jnp.int32), zeros(leaf_value.dtype), zeros(jnp.int32))

            def not_at_root(carry):
                return jnp.any(carry[1] != root_idx) & (carry[0] < n_nodes)

            def climb(carry):
                step, node, ret, child_value, parents, actions, parent_values, parent_counts, child_values, child_counts = carry
                live = node != root_idx
                parent = jnp.where(live, tree.parents[lanes, node], 0)
                action = jnp.where(live, tree.action_from_parent[lanes, node], 0)
                count = tree.node_visits[lanes, parent]
                ret = jnp.where(live, tree.children_rewards[lanes, parent, action] + tree.children_discounts[lanes, parent, action] * ret, ret)
                parent_value = (tree.node_values[lanes, parent] * count + ret) / (count + 1.0)
                child_count = tree.children_visits[lanes, parent, action] + 1
                parents, actions, parent_values = parents.at[:, step].set(jnp.where(live, parent, n_nodes)), actions.at[:, step].set(action), parent_values.at[:, step].set(parent_value)
                parent_counts, child_values, child_counts = parent_counts.at[:, step].set(count + 1), child_values.at[:, step].set(child_value), child_counts.at[:, step].set(child_count)
                next_node, next_child_value = jnp.where(live, parent, root_idx), jnp.where(live, parent_value, child_value)
                return (step + 1, next_node, ret, next_child_value, parents, actions, parent_values, parent_counts, child_values, child_counts)

            _, _, _, _, parents, actions, parent_values, parent_counts, child_values, child_counts = jax.lax.while_loop(not_at_root, climb, carry0)
            rows = lanes[:, None]
            node_values, node_visits = tree.node_values.at[rows, parents].set(parent_values, mode="drop"), tree.node_visits.at[rows, parents].set(parent_counts, mode="drop")
            new_child_values = tree.children_values.at[rows, parents, actions].set(child_values, mode="drop")
            new_child_visits = tree.children_visits.at[rows, parents, actions].set(child_counts, mode="drop")
            return tree.replace(node_values=node_values, node_visits=node_visits, children_values=new_child_values, children_visits=new_child_visits)


        def gumbel_search_batched(params, states, key, sims, considered, width=None, min_legal=2, max_legal=None):
            width = considered if width is None else width
            max_legal = considered if max_legal is None else max_legal
            root = root_fn(params, states)
            n_states = root.value.shape[0]
            invalid = ~states.legal_action_mask
            logits = _mask_invalid_actions(root.prior_logits, invalid)
            n_considered = jnp.clip((~invalid).sum(-1), 1, jnp.minimum(considered, width))
            _, top_idx = jax.lax.top_k(logits, width)
            candidates = jnp.sort(top_idx, axis=-1).astype(jnp.int32)
            candidate_legal = jnp.take_along_axis(~invalid, candidates, -1)

            embeddings = jax.tree.map(lambda leaf: jnp.repeat(leaf, width, axis=0), root.embedding)
            key, step_key = jax.random.split(key)
            child_out, child_emb = recurrent_fn(params, step_key, candidates.reshape(-1), embeddings)
            child_root = mctx.RootFnOutput(prior_logits=child_out.prior_logits, value=child_out.value, embedding=child_emb)

            visit_table_np, max_visits_np = schedule(sims, considered)
            capacity = max(int(max_visits_np[min_legal : max_legal + 1].max()), 1)
            n_lanes = n_states * width
            tree = mctx_search.instantiate_tree_from_root(child_root, capacity, root_invalid_actions=jnp.zeros((n_lanes, n_actions), bool), extra_data=None)
            value_traj = jnp.zeros((capacity + 1, n_lanes), child_out.value.dtype).at[0].set(child_out.value)
            n_steps = jnp.minimum(jnp.max(jnp.asarray(max_visits_np)[n_considered]), capacity)
            lane_rows = jnp.arange(n_lanes)

            def simulate_once(step, carry):
                key, tree, value_traj = carry
                key, sim_key, expand_key = jax.random.split(key, 3)
                parent, action = mctx_search.simulate(jax.random.split(sim_key, n_lanes), tree, select_fn, capacity)
                next_node = tree.children_index[lane_rows, parent, action]
                next_node = jnp.where(next_node == mctx_search.Tree.UNVISITED, step + 1, next_node)
                tree = mctx_search.expand(params, expand_key, tree, recurrent_fn, parent, action, next_node)
                tree = backward(tree, next_node)
                return key, tree, value_traj.at[step + 1].set(tree.node_values[:, 0])

            _, tree, value_traj = jax.lax.fori_loop(0, n_steps, simulate_once, (key, tree, value_traj))

            value_traj = value_traj.reshape(capacity + 1, n_states, width).transpose(1, 0, 2)
            child_reward, child_discount = child_out.reward.reshape(n_states, width), child_out.discount.reshape(n_states, width)
            visit_table = jnp.asarray(visit_table_np)
            candidate_idx = jnp.arange(width)

            def replay(all_logits, raw_value, candidates, legal, reward, discount, value_traj, n_considered):
                probs = jnp.maximum(jnp.finfo(all_logits.dtype).tiny, jax.nn.softmax(all_logits)[candidates])
                cand_logits = (all_logits - jnp.max(all_logits))[candidates]

                def score(counts, target_count):
                    q_values = reward + discount * value_traj[jnp.clip(counts - 1, 0, capacity), candidate_idx]
                    visited = counts > 0
                    total_visits = counts.sum()
                    visited_prob = jnp.sum(jnp.where(visited, probs, 0.0))
                    weighted_q = jnp.sum(jnp.where(visited, probs * q_values / jnp.where(visited, visited_prob, 1.0), 0.0))
                    mixed = (raw_value + total_visits * weighted_q) / (total_visits + 1)
                    completed = jnp.where(visited, q_values, mixed)
                    q_min, q_max = jnp.minimum(completed.min(), mixed), jnp.maximum(completed.max(), mixed)
                    q_scaled = (completed - q_min) / jnp.maximum(q_max - q_min, 1e-8)
                    scores = jnp.maximum(-1e9, cand_logits + (maxvisit_init + counts.max()) * value_scale * q_scaled)
                    scores = scores + jnp.where(counts == target_count, 0.0, -jnp.inf)
                    return jnp.where(legal, scores, -jnp.inf), q_values

                def add_visit(sim_idx, counts):
                    return counts.at[jnp.argmax(score(counts, visit_table[n_considered, sim_idx])[0])].add(1)

                counts = jax.lax.fori_loop(0, sims, add_visit, jnp.zeros(width, jnp.int32))
                scores, q_values = score(counts, counts.max())
                value = (raw_value + jnp.sum(jnp.where(counts > 0, counts * q_values, 0.0))) / (1 + counts.sum())
                return candidates[jnp.argmax(scores)], value

            return jax.vmap(replay)(logits, root.value, candidates, candidate_legal, child_reward, child_discount, value_traj, n_considered)

        max_children, max_depth = 128, 64

        def topk_priors(logits, legal):
            masked = jnp.where(legal, logits, -jnp.inf)
            top_logits, top_actions = jax.lax.top_k(masked, max_children)
            valid = jnp.isfinite(top_logits)
            probs = jax.nn.softmax(jnp.where(valid, top_logits, -1e9), axis=-1)
            probs = jnp.where(valid, probs, 0.0)
            return top_actions.astype(jnp.int32), probs.astype(jnp.float32), valid

        def search_puct(params, states, sims, batch_size, c_init, c_base, fpu_red):
            leaf_batch = min(batch_size, sims)
            n_batches = (sims + leaf_batch - 1) // leaf_batch
            capacity = n_batches * leaf_batch + 1

            root = root_fn(params, states)
            root_actions, root_priors, root_valid = topk_priors(root.prior_logits[0], states.legal_action_mask[0])
            root_value = root.value[0].astype(jnp.float32)

            node_zeros, child_zeros = lambda dtype: jnp.zeros((capacity,), dtype), lambda dtype: jnp.zeros((capacity, max_children), dtype)
            nodes0 = (node_zeros(jnp.int32).at[0].set(1), node_zeros(jnp.float32).at[0].set(root_value), node_zeros(jnp.float32).at[0].set(root_value), node_zeros(bool))
            children0 = (
                child_zeros(jnp.int32).at[0].set(root_actions),
                child_zeros(jnp.float32).at[0].set(root_priors),
                child_zeros(bool).at[0].set(root_valid),
                jnp.full((capacity, max_children), -1, jnp.int32),
                child_zeros(jnp.int32),
                child_zeros(jnp.float32),
            )
            emb0 = jax.tree.map(lambda leaf: jnp.zeros((capacity,) + leaf.shape[1:], leaf.dtype).at[0].set(leaf[0]), root.embedding)
            tree0 = PUCTTree(*nodes0, *children0, emb0, jnp.int32(1))
            depth_idx = jnp.arange(max_depth, dtype=jnp.int32)

            def batch_step(_, tree):
                def select_leaf(lane, carry):
                    def not_done(walk):
                        return ~walk.done

                    def descend(walk):
                        node, depth = walk.node, walk.depth
                        child_n = tree.child_visits[node]
                        child_vloss = carry.vloss[node]
                        child_eff = child_n + child_vloss
                        total_eff = jnp.sum(child_eff).astype(jnp.float32)
                        visited_prior = jnp.sum(jnp.where(child_eff > 0, tree.child_prior[node], 0.0))
                        parent_q = tree.node_vsum[node] / jnp.maximum(tree.node_visits[node], 1).astype(jnp.float32)
                        fpu = parent_q - fpu_red * jnp.sqrt(visited_prior)
                        q_eff = jnp.where(child_eff > 0, (tree.child_vsum[node] - child_vloss.astype(jnp.float32)) / jnp.maximum(child_eff, 1).astype(jnp.float32), fpu)
                        c_puct_now = c_init + jnp.log((total_eff + c_base + 1.0) / c_base)
                        scores = q_eff + c_puct_now * tree.child_prior[node] * jnp.sqrt(total_eff + 1.0) / (1.0 + child_eff.astype(jnp.float32))
                        slot = jnp.argmax(jnp.where(tree.child_valid[node], scores, -jnp.inf)).astype(jnp.int32)

                        next_node = tree.child_idx[node, slot]
                        hit_unexpanded = next_node == -1
                        hit_term = (~hit_unexpanded) & (tree.node_term[jnp.maximum(next_node, 0)] | (depth + 1 >= max_depth))
                        done = hit_unexpanded | hit_term
                        path_u, path_slot = walk.path_u.at[depth].set(node), walk.path_slot.at[depth].set(slot)
                        return Descent(jnp.where(done, node, next_node), depth + 1, path_u, path_slot, done, node, slot, jnp.maximum(next_node, 0), hit_unexpanded)

                    zero_int, zero_bool, zero_path = jnp.int32(0), jnp.bool_(False), jnp.zeros(max_depth, jnp.int32)
                    walk = jax.lax.while_loop(not_done, descend, Descent(zero_int, zero_int, zero_path, zero_path, zero_bool, zero_int, zero_int, zero_int, zero_bool))

                    is_new = walk.hit_unexpanded & (carry.vloss[walk.parent, walk.slot] == 0)
                    on_path = depth_idx < walk.depth
                    vloss = carry.vloss.at[jnp.where(on_path, walk.path_u, capacity), jnp.where(on_path, walk.path_slot, 0)].add(jnp.where(on_path, 1, 0), mode="drop")
                    lane_values = (walk.path_u, walk.path_slot, walk.depth, walk.parent, walk.slot, walk.leaf_nid, is_new, ~walk.hit_unexpanded)
                    return SelectCarry(vloss, *(field.at[lane].set(value) for field, value in zip(carry[1:], lane_values)))

                zero_paths, zero_ints, zero_bools = jnp.zeros((leaf_batch, max_depth), jnp.int32), jnp.zeros((leaf_batch,), jnp.int32), jnp.zeros((leaf_batch,), bool)
                select0 = SelectCarry(jnp.zeros((capacity, max_children), jnp.int32), zero_paths, zero_paths, zero_ints, zero_ints, zero_ints, zero_ints, zero_bools, zero_bools)
                selected = jax.lax.fori_loop(0, leaf_batch, select_leaf, select0)

                parent_emb = jax.tree.map(lambda leaf: leaf[selected.leaf_par], tree.node_emb)
                leaf_actions = tree.child_act[selected.leaf_par, selected.leaf_slot]
                mover = parent_emb.current_player
                leaf_states = jax.vmap(fast_step)(parent_emb, leaf_actions)
                leaf_logits, leaf_wdl, _ = forward(params, leaf_states.observation)
                leaf_reward = leaf_states.rewards[jnp.arange(leaf_batch), mover]
                leaf_values = jnp.where(leaf_states.terminated, -leaf_reward, wdl_to_value(leaf_wdl)).astype(jnp.float32)
                new_actions, new_priors, new_valid = jax.vmap(topk_priors)(leaf_logits, leaf_states.legal_action_mask)
                leaf_emb = strip_obs(leaf_states)

                def commit_leaf(lane, tree):
                    expand = selected.is_expand[lane] & (tree.next_id < capacity)
                    terminal = selected.is_term[lane]
                    backup = expand | terminal

                    new_id = jnp.where(expand, tree.next_id, capacity)
                    node_visits = tree.node_visits.at[new_id].set(1, mode="drop")
                    node_vsum = tree.node_vsum.at[new_id].set(leaf_values[lane], mode="drop")
                    node_raw_v = tree.node_raw_v.at[new_id].set(leaf_values[lane], mode="drop")
                    node_term = tree.node_term.at[new_id].set(leaf_states.terminated[lane], mode="drop")
                    child_act = tree.child_act.at[new_id].set(new_actions[lane], mode="drop")
                    child_prior = tree.child_prior.at[new_id].set(new_priors[lane], mode="drop")
                    child_valid = tree.child_valid.at[new_id].set(new_valid[lane], mode="drop")
                    child_idx = tree.child_idx.at[jnp.where(expand, selected.leaf_par[lane], capacity), selected.leaf_slot[lane]].set(tree.next_id, mode="drop")
                    node_emb = jax.tree.map(lambda field, rows: field.at[new_id].set(rows[lane], mode="drop"), tree.node_emb, leaf_emb)

                    term_id = jnp.where(terminal, selected.leaf_nid[lane], capacity)
                    term_value = node_raw_v[selected.leaf_nid[lane]]
                    node_visits = node_visits.at[term_id].add(1, mode="drop")
                    node_vsum = node_vsum.at[term_id].add(term_value, mode="drop")

                    leaf_value = jnp.where(expand, leaf_values[lane], term_value)
                    path_len = selected.path_len[lane]
                    on_path = (depth_idx < path_len) & backup
                    dist = (path_len - 1) - depth_idx
                    sign = jnp.where((dist & 1) == 0, -1.0, 1.0)
                    backup_values = jnp.where(on_path, sign * leaf_value, 0.0)
                    backup_counts = jnp.where(on_path, 1, 0)
                    path_nodes = jnp.where(on_path, selected.path_u[lane], capacity)
                    path_slots = jnp.where(on_path, selected.path_slot[lane], 0)

                    child_visits = tree.child_visits.at[path_nodes, path_slots].add(backup_counts, mode="drop")
                    child_vsum = tree.child_vsum.at[path_nodes, path_slots].add(backup_values, mode="drop")
                    node_visits = node_visits.at[path_nodes].add(backup_counts, mode="drop")
                    node_vsum = node_vsum.at[path_nodes].add(backup_values, mode="drop")
                    next_id = tree.next_id + expand.astype(jnp.int32)

                    return PUCTTree(node_visits, node_vsum, node_raw_v, node_term, child_act, child_prior, child_valid, child_idx, child_visits, child_vsum, node_emb, next_id)

                return jax.lax.fori_loop(0, leaf_batch, commit_leaf, tree)

            final_tree = jax.lax.fori_loop(0, n_batches, batch_step, tree0)
            root_visits, root_vsum = final_tree.child_visits[0], final_tree.child_vsum[0]
            root_q = root_vsum / jnp.maximum(root_visits, 1).astype(jnp.float32)
            tie_score = root_visits.astype(jnp.float32) + 1e-4 * (root_q + 1.0) + 1e-6 * final_tree.child_prior[0]
            best_slot = jnp.argmax(jnp.where(final_tree.child_valid[0], tie_score, -jnp.inf))
            best_action = final_tree.child_act[0, best_slot]
            best_value = jnp.where(root_visits[best_slot] > 0, root_q[best_slot], root_value)
            return best_action[None], best_value[None]

        self._gumbel_seq = jax.jit(gumbel_search, static_argnums=(3, 4))
        self._gumbel_batched = jax.jit(gumbel_search_batched, static_argnums=(3, 4, 5, 6, 7))
        self._puct = jax.jit(search_puct, static_argnums=(2, 3))
        self.batched = batched
        self.search_mode = search_mode
        self.puct_batch = puct_batch
        self.c_puct = c_puct
        self.c_puct_base = c_puct_base
        self.fpu_reduction = fpu_reduction
        self._policy = jax.jit(policy_only)
        self._forward = jax.jit(forward)
        self._init = jax.jit(env.init)
        self._step = jax.jit(env.step)

        to_plane = np.asarray(TO_PLANE)
        self._to_plane, self._plane_to_square = to_plane, np.full((64, 73), -1, np.int32)
        for from_sq in range(64):
            for to_sq in range(64):
                if to_plane[from_sq, to_sq] >= 0:
                    self._plane_to_square[from_sq, to_plane[from_sq, to_sq]] = to_sq

        self.m_max = m_max
        self._max_visits_cache = {}
        self.ladder = sorted(set(ladder))
        self.est = {}
        self.ready = threading.Event()
        self.key = jax.random.PRNGKey(0)
        self._reset_position()

    @staticmethod
    def buckets(considered):
        return [(10, considered, considered), (2, 9, 9)] if considered >= 10 else [(2, considered, considered)]

    def search(self, states, key, sims, n_legal=None):
        if self.search_mode == "puct":
            leaf_batch = self.puct_batch if self.batched else 1
            return self._puct(self.params, states, sims, leaf_batch, self.c_puct, self.c_puct_base, self.fpu_reduction)
        considered = min(self.m_max, sims)
        if not self.batched:
            return self._gumbel_seq(self.params, states, key, sims, considered)
        if n_legal is None:
            n_legal = int(np.asarray(states.legal_action_mask).sum())
        n_legal = max(2, min(considered, n_legal))
        min_legal, max_legal, width = next(bucket for bucket in self.buckets(considered) if bucket[0] <= n_legal <= bucket[1])
        return self._gumbel_batched(self.params, states, key, sims, considered, width, min_legal, max_legal)

    @staticmethod
    def _square(name):
        return "abcdefgh".index(name[0]) * 8 + (int(name[1]) - 1)

    @staticmethod
    def _mirror(square):
        return (square // 8) * 8 + (7 - (square % 8))

    def uci_to_action(self, uci, color):
        from_sq, to_sq = self._square(uci[0:2]), self._square(uci[2:4])
        if color == 1:
            from_sq, to_sq = self._mirror(from_sq), self._mirror(to_sq)
        if uci[4:5] in ("r", "b", "n"):
            return int(from_sq * 73 + "rbn".index(uci[4]) * 3 + {1: 0, 9: 1, -7: 2}[to_sq - from_sq])
        return int(from_sq * 73 + self._to_plane[from_sq, to_sq])

    def action_to_uci(self, action, color):
        action = int(action)
        from_sq, plane = action // 73, action % 73
        if plane < 9:
            to_sq, promo = from_sq + {0: 1, 1: 9, 2: -7}[plane % 3], plane // 3
        else:
            to_sq, promo = int(self._plane_to_square[from_sq, plane]), -1
        if color == 1:
            from_sq, to_sq = self._mirror(from_sq), self._mirror(to_sq)
        square_name = lambda square: "abcdefgh"[square // 8] + str(square % 8 + 1)
        return square_name(from_sq) + square_name(to_sq) + ("rbn"[promo] if promo >= 0 else "")

    def to_move(self, board, action):
        import chess

        color = 0 if board.turn == chess.WHITE else 1
        uci = self.action_to_uci(action, color)
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves and len(uci) == 4:
            move = chess.Move.from_uci(uci + "q")
        return move if move in board.legal_moves else None

    def _reset_position(self, fen=None):
        import chess

        self.board = chess.Board(fen) if fen else chess.Board()
        self.base_fen, self.moves = fen, []
        self.state = self.from_fen(fen) if fen else self._init(self.jax.random.PRNGKey(0))

    def set_position(self, fen, moves):
        import chess

        if fen != self.base_fen or moves[: len(self.moves)] != self.moves:
            self._reset_position(fen)
        for uci in moves[len(self.moves) :]:
            color = 0 if self.board.turn == chess.WHITE else 1
            move = chess.Move.from_uci(uci)
            if move not in self.board.legal_moves:
                raise ValueError(f"illegal move from GUI: {uci} in {self.board.fen()}")
            self.state = self._step(self.state, self.uci_to_action(uci, color))
            self.board.push(move)
            self.moves.append(uci)

    def _batched(self):
        return self.jax.tree.map(lambda leaf: leaf[None], self.state)

    def run(self, sims):
        import chess

        start = time.perf_counter()
        states = self._batched()
        action = None
        if not bool(self.state.terminated) and sims > 1:
            self.key, search_key = self.jax.random.split(self.key)
            actions, values = self.search(states, search_key, sims, self.board.legal_moves.count())
            action, value = int(actions[0]), float(values[0])
        move = self.to_move(self.board, action) if action is not None else None
        if move is None:
            color = 0 if self.board.turn == chess.WHITE else 1
            legal = np.zeros(n_actions, bool)
            for legal_move in self.board.legal_moves:
                legal[self.uci_to_action(legal_move.uci(), color)] = True
            actions, values = self._policy(self.params, states, self.jnp.asarray(legal)[None])
            action, value = int(actions[0]), float(values[0])
            move = self.to_move(self.board, action)
        return move, value, time.perf_counter() - start

    def warmup(self):
        saved = (self.board, self.base_fen, self.moves, self.state)
        self._reset_position()
        for sims in self.ladder:
            if self.search_mode == "gumbel" and self.batched and sims > 1:
                considered = min(self.m_max, sims)
                for min_legal, max_legal, width in self.buckets(considered):
                    self.jax.block_until_ready(self._gumbel_batched(self.params, self._batched(), self.key, sims, considered, width, min_legal, max_legal))
            self.run(sims)
            times = [self.run(sims)[2] for _ in range(3)]
            self.est[sims] = float(np.median(times))
            log(f"sims {sims:5d}: {self.est[sims] * 1e3:8.1f} ms")
        self.set_position(None, ["e2e4", "e7e5"])
        self.board, self.base_fen, self.moves, self.state = saved
        self.ready.set()

    def cost_factor(self, sims):
        if self.search_mode != "gumbel" or not self.batched or sims <= 1:
            return 1.0
        considered = min(self.m_max, sims)
        if (sims, considered) not in self._max_visits_cache:
            self._max_visits_cache[(sims, considered)] = self._schedule(sims, considered)[1]
        max_visits = self._max_visits_cache[(sims, considered)]
        n_legal = min(considered, self.board.legal_moves.count())
        return (max_visits[n_legal] + 2) / (max_visits[considered] + 2)

    def pick_sims(self, budget_s):
        fits = [sims for sims in self.ladder if self.est.get(sims, 1e9) * self.cost_factor(sims) <= budget_s]
        return max(fits) if fits else self.ladder[0]


def cp_from_value(value):
    value = max(-0.999, min(0.999, value))
    return int(round(90 * math.tan(1.5637541897 * value)))


def main():
    global _UCI_LOG
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", required=True, help="net_itNNNNN.npz")
    parser.add_argument("--arch", default=None, help="arch.json (default: next to --net)")
    parser.add_argument("--ladder", default=default_ladder, help="simulation sizes to compile")
    parser.add_argument("--m", type=int, default=16, help="max considered actions (BEST_M)")
    parser.add_argument("--fp16", action="store_true", help="run the convolutions in fp16")
    parser.add_argument("--value-scale", type=float, default=1.0, help="Gumbel c_scale: weight of Q against the prior; the weight also grows with visits")
    parser.add_argument("--maxvisit-init", type=float, default=50.0, help="Gumbel c_visit")
    parser.add_argument("--batched", action="store_true", help="batched search (Gumbel candidate lanes or PUCT virtual-loss leaf batching)")
    parser.add_argument("--search", choices=("gumbel", "puct"), default="gumbel", help="root/tree search algorithm")
    parser.add_argument("--batch-size", type=int, default=16, help="virtual-loss leaf batch size for --search puct --batched")
    parser.add_argument("--c-puct", type=float, default=1.75, help="PUCT c_init")
    parser.add_argument("--c-puct-base", type=float, default=19652.0, help="PUCT c_base")
    parser.add_argument("--fpu-reduction", type=float, default=0.25, help="PUCT FPU reduction")
    parser.add_argument("--cache", default=os.path.expanduser("~/.cache/az_uci_xla"))
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--uci-log", action="store_true", help="also send diagnostics as 'info string'")
    args = parser.parse_args()
    _UCI_LOG = args.uci_log
    arch = args.arch or os.path.join(os.path.dirname(os.path.abspath(args.net)), "arch.json")
    ladder = [int(sims) for sims in args.ladder.split(",")]
    puct = dict(puct_batch=args.batch_size, c_puct=args.c_puct, c_puct_base=args.c_puct_base, fpu_reduction=args.fpu_reduction)
    gumbel = dict(value_scale=args.value_scale, maxvisit_init=args.maxvisit_init)
    engine = Engine(args.net, arch, ladder, args.m, args.cache, fp16=args.fp16, batched=args.batched, search_mode=args.search, **gumbel, **puct)
    if args.selftest:
        return selftest(engine)

    options = {"Sims": 0, "MoveOverhead": 100, "MaxConsidered": args.m}
    threading.Thread(target=engine.warmup, daemon=True).start()

    def send(text):
        print(text, flush=True)

    for line in sys.stdin:
        tokens = line.strip().split()
        if not tokens:
            continue
        command = tokens[0]
        if command == "uci":
            mode = f"PUCT B={args.batch_size}" if args.search == "puct" else f"Gumbel m={args.m}"
            send(f"id name AZ-JAX ({engine.n_params / 1e6:.1f}M, {mode}{', fp16' if args.fp16 else ''}{', batched' if args.batched else ''})")
            send("id author devvrath123")
            send("option name Sims type spin default 0 min 0 max 65536")
            send("option name MoveOverhead type spin default 100 min 0 max 5000")
            send(f"option name MaxConsidered type spin default {args.m} min 1 max 256")
            send("option name Threads type spin default 1 min 1 max 1")
            send("option name Hash type spin default 16 min 1 max 65536")
            send("uciok")
        elif command == "isready":
            engine.ready.wait()
            send("readyok")
        elif command == "setoption":
            try:
                name = tokens[tokens.index("name") + 1]
                value = int(tokens[tokens.index("value") + 1])
                if name in options:
                    options[name] = value
                if name == "MaxConsidered":
                    engine.m_max = value
            except (ValueError, IndexError):
                pass
        elif command == "ucinewgame":
            engine._reset_position()
        elif command == "position":
            fen, moves = None, []
            if "fen" in tokens:
                fen_start = tokens.index("fen") + 1
                fen_end = tokens.index("moves") if "moves" in tokens else len(tokens)
                fen = " ".join(tokens[fen_start:fen_end])
            if "moves" in tokens:
                moves = tokens[tokens.index("moves") + 1 :]
            engine.set_position(fen, moves)
        elif command == "go":
            engine.ready.wait()
            limits = {}
            for field in ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes"):
                if field in tokens:
                    limits[field] = int(tokens[tokens.index(field) + 1])
            white = engine.board.turn
            overhead = options["MoveOverhead"] / 1000.0
            if options["Sims"] > 0:
                sims = options["Sims"]
            elif "nodes" in limits:
                sims = limits["nodes"]
            elif "movetime" in limits:
                sims = engine.pick_sims(max(0.0, limits["movetime"] / 1000.0 - overhead))
            elif ("wtime" if white else "btime") in limits:
                time_left = limits["wtime" if white else "btime"] / 1000.0
                increment = limits.get("winc" if white else "binc", 0) / 1000.0
                moves_to_go = limits.get("movestogo") or max(20, 40 - len(engine.moves) // 4)
                budget = time_left / moves_to_go + 0.75 * increment
                budget = min(budget, 0.25 * time_left + 0.5 * increment)
                sims = engine.pick_sims(max(0.0, budget - overhead))
            else:
                sims = 64
            cost = engine.cost_factor(sims)
            move, value, elapsed = engine.run(sims)
            if sims in engine.est:
                engine.est[sims] = 0.8 * engine.est[sims] + 0.2 * elapsed / cost
            send(f"info depth 1 nodes {sims} time {int(elapsed * 1000)} score cp {cp_from_value(value)} pv {move.uci()}")
            send(f"bestmove {move.uci()}")
        elif command == "stop":
            pass
        elif command == "quit":
            break


def selftest(engine, games=30, seed=0):
    import random

    import chess

    rng = random.Random(seed)
    n_positions = 0
    for _ in range(games):
        engine._reset_position()
        for _ in range(200):
            if engine.board.is_game_over(claim_draw=True) or bool(engine.state.terminated):
                break
            color = 0 if engine.board.turn == chess.WHITE else 1
            want = sorted(engine.uci_to_action(move.uci(), color) for move in engine.board.legal_moves)
            have = sorted(np.nonzero(np.asarray(engine.state.legal_action_mask))[0].tolist())
            assert want == have, f"legal-set mismatch at {engine.board.fen()}"
            for move in engine.board.legal_moves:
                assert engine.to_move(engine.board, engine.uci_to_action(move.uci(), color)) == move, move.uci()
            n_positions += 1
            uci = rng.choice(list(engine.board.legal_moves)).uci()
            engine.set_position(None, engine.moves + [uci])
    print(f"selftest: {n_positions} positions, all legal moves round-trip, legal sets identical")
    engine.warmup()
    print("selftest: timing", {sims: f"{secs * 1e3:.0f} ms" for sims, secs in engine.est.items()})
    return 0


def compare_precision(net_path, arch_path=None, n_pos=2000, seed=0):
    import random

    import jax
    import jax.numpy as jnp

    arch_path = arch_path or os.path.join(os.path.dirname(os.path.abspath(net_path)), "arch.json")
    engine32 = Engine(net_path, arch_path, [1], 16, None, fp16=False)
    engine16 = Engine(net_path, arch_path, [1], 16, None, fp16=True)
    rng = random.Random(seed)
    obs, legal = [], []
    while len(obs) < n_pos:
        engine32._reset_position()
        for _ in range(rng.randint(0, 120)):
            if engine32.board.is_game_over(claim_draw=True) or bool(engine32.state.terminated):
                break
            engine32.set_position(None, engine32.moves + [rng.choice(list(engine32.board.legal_moves)).uci()])
        if bool(engine32.state.terminated):
            continue
        obs.append(np.asarray(engine32.state.observation))
        legal.append(np.asarray(engine32.state.legal_action_mask))
    obs_batch, legal_batch = jnp.asarray(np.stack(obs)), jnp.asarray(np.stack(legal))
    outputs = {}
    for name, engine in (("fp32", engine32), ("fp16", engine16)):
        logits, wdl, _ = engine._forward(engine.params, obs_batch)
        logits = jnp.where(legal_batch, logits.astype(jnp.float32), -jnp.inf)
        outputs[name] = (jax.nn.log_softmax(logits, -1), jax.nn.softmax(wdl.astype(jnp.float32), -1))
    (logp32, wdl32), (logp16, wdl16) = outputs["fp32"], outputs["fp16"]
    probs32 = jnp.exp(logp32)
    policy_kl = jnp.where(legal_batch, probs32 * (logp32 - logp16), 0.0).sum(-1)
    value32, value16 = wdl32[:, 0] - wdl32[:, 2], wdl16[:, 0] - wdl16[:, 2]
    agree, value_diff = float((logp32.argmax(-1) == logp16.argmax(-1)).mean()), jnp.abs(value32 - value16)
    finite = bool(jnp.isfinite(jnp.where(legal_batch, logp16, 0.0)).all() & jnp.isfinite(wdl16).all())
    result = dict(positions=len(obs), top_move_agree=agree, mean_policy_kl=float(policy_kl.mean()), max_abs_value_diff=float(value_diff.max()), mean_abs_value_diff=float(value_diff.mean()), finite=finite)
    print("fp16 vs fp32:", result)
    return result


def compare_search(net_path, arch_path=None, n_pos=24, sims_list=(64, 1024), fp16=True, seed=0):
    import jax
    import jax.numpy as jnp

    arch_path = arch_path or os.path.join(os.path.dirname(os.path.abspath(net_path)), "arch.json")
    engine = Engine(net_path, arch_path, [1], 16, None, fp16=False, batched=True)
    timed = Engine(net_path, arch_path, [1], 16, None, fp16=True, batched=True) if fp16 else engine
    env = engine.env
    init, step = jax.jit(jax.vmap(env.init)), jax.jit(jax.vmap(env.step))
    states = init(jax.random.split(jax.random.PRNGKey(seed), n_pos))
    key = jax.random.PRNGKey(seed + 1)
    plies = np.random.default_rng(seed).integers(0, 120, n_pos)
    for ply in range(120):
        key, move_key = jax.random.split(key)
        next_states = step(states, jax.random.categorical(move_key, jnp.where(states.legal_action_mask, 0.0, -jnp.inf)))
        keep = jnp.asarray(ply < plies) & ~next_states.terminated
        states = jax.tree.map(lambda new, old: jnp.where(keep.reshape((-1,) + (1,) * (new.ndim - 1)), new, old), next_states, states)
    n_legal = np.asarray(states.legal_action_mask).sum(-1)
    print(f"{n_pos} positions, legal moves {n_legal.min()}-{n_legal.max()} ({int((n_legal < 10).sum())} with < 10)", flush=True)
    for sims in sims_list:
        same = []
        for pos in range(n_pos):
            if n_legal[pos] == 0:
                continue
            single = jax.tree.map(lambda leaf: leaf[pos : pos + 1], states)
            considered = min(16, sims)
            seq_action, _ = engine._gumbel_seq(engine.params, single, jax.random.PRNGKey(5), sims, considered)
            batched_action, _ = engine.search(single, jax.random.PRNGKey(5), sims)
            same.append(int(seq_action[0]) == int(batched_action[0]))
        start_states = timed._batched()
        times = {}
        for name in ("sequential", "batched"):
            timed.batched = name == "batched"
            run_search = lambda: timed.search(start_states, jax.random.PRNGKey(0), sims)
            jax.block_until_ready(run_search())
            start = time.perf_counter()
            for _ in range(3):
                out = run_search()
            jax.block_until_ready(out)
            times[name] = (time.perf_counter() - start) / 3
        timed.batched = True
        t_seq, t_bat = times["sequential"], times["batched"]
        print(f"sims {sims:5d}: same move {np.mean(same):.3f} ({len(same)} positions) | {'fp16 ' if fp16 else ''}sequential {t_seq * 1e3:7.0f} ms | batched {t_bat * 1e3:7.0f} ms | x{t_seq / t_bat:.2f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
