"""Deterministic full-state MiniGrid adapter. All physical actions use env.step."""
from collections import deque
from functools import lru_cache
import gymnasium as gym
import minigrid
from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import Ball

LIMIT = 80
DIRS = tuple(tuple(map(int, d)) for d in DIR_TO_VEC)
KINDS = ("plain", "blocked", "side")
ENVS = {k: gym.make("MiniGrid-" + ("Blocked" if k == "blocked" else "") +
                    "UnlockPickup-v0", max_steps=LIMIT).unwrapped for k in KINDS}


def reset(kind, seed):
    e = ENVS[kind]
    e.reset(seed=seed)
    if kind == "side":
        # A distractor, never on the door's approach tile. Preserve the native box.
        free = [(x, y) for x in range(1, 4) for y in range(1, 5)
                if not e.grid.get(x, y) and (x, y) != tuple(e.agent_pos)]
        e.put_obj(Ball("blue"), *free[seed % len(free)])
    return e


def state(e):
    cells = {o.type: (i % e.width, i // e.width) for i, o in enumerate(e.grid.grid)
             if o and o.type != 'wall'}
    d = cells['door']
    return (tuple(map(int, e.agent_pos)), int(e.agent_dir), d, e.grid.get(*d).is_open,
            cells.get('key'), cells.get('ball'), cells.get('box'),
            e.carrying.type if e.carrying else 'empty')


@lru_cache(30000)
def options(s):
    # BFS over (position,heading); find the shortest way to face each cell.
    p, h, door, opened, key, ball, box, hand = s
    q = deque([(p, h, ())])
    seen, faces = set(), {}
    while q:
        a, b, path = q.popleft()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        dx, dy = DIRS[b]
        x, y = t = (a[0] + dx, a[1] + dy)
        q.append((a, (b-1) % 4, path+(0,)))
        q.append((a, (b+1) % 4, path+(1,)))
        if not (1 <= x <= 9 and 1 <= y <= 4) or (x == 5 and t != door):
            continue
        faces.setdefault(t, path)
        if t not in (key, ball, box) and (t != door or opened):
            q.append((t, b, path+(2,)))
    if hand == 'empty':
        if box in faces:
            return [('box', box, faces[box]+(3,))]
        return [(name, t, faces[t]+(3,)) for name, t in [('key', key), ('ball', ball)]
                if t in faces]
    if hand == 'key' and not opened and door in faces:
        return [('open', door, faces[door]+(5,))]
    return [('drop', t, path+(4,)) for t, path in faces.items()
            if t not in (door, key, ball, box)][:4]


def features(s, candidate, used):
    p, h, d, opened, key, ball, box, hand = s
    name, t, path = candidate
    approach = (d[0]-1, d[1])
    return list(map(float, [
        name == 'key', name == 'ball', name == 'drop', hand == 'key', hand == 'ball',
        opened, ball == approach, key == approach, ball is not None,
        t == approach, t == (d[0]+1, d[1]), len(path)/10, used,
        (t[0]-d[0])/5, (t[1]-d[1])/4, (p[0]-d[0])/5, (p[1]-d[1])/4,
        abs(t[0]-d[0])+abs(t[1]-d[1]) == 1,
    ]))


def run(task, net=None, expert=False, force=None, capture=False):
    """force=(atomic prefix, expected state, alternative index, prior decisions)."""
    e = reset(*task)
    actions, log, history, frames = [], [], [], []
    success = False
    initial = state(e)
    if capture:
        frames.append(initial)
    def step(a):
        nonlocal success
        _, reward, done, truncated, _ = e.step(a)
        actions.append(a)
        if capture:
            frames.append(state(e))
        success = bool(reward > 0 and done)
        return done or truncated
    if force:
        prefix, expected, idx, prior = force
        for a in prefix:
            if step(a):
                raise ValueError("prefix reached a terminal state")
        assert state(e) == expected
        history.extend(prior)
    while len(actions) < LIMIT:
        s = state(e)
        choices = options(s)
        if not choices:
            break
        keys = [(s[3], s[7], name, t) for name, t, _ in choices]
        def repeats(k):
            return sum((a[:3] == k[:3] if k[2] != 'drop' else a == k) for a in history)
        xs = [features(s, c, repeats(k)) for c, k in zip(choices, keys)]
        # Same novelty penalty and navigation cost in every group.
        scores = [x[0]*0.6 - 0.3*x[11] - 1.2*x[12] for x in xs]
        if expert:
            scores = [v + 4*x[1]*x[6] - 4*x[2]*(x[9]+x[10])
                      for v, x in zip(scores, xs)]
        elif net is not None and len(choices) > 1:
            scores = [a+b for a, b in zip(scores, net(xs))]
        j = idx if force and not log else max(range(len(choices)), key=scores.__getitem__)
        name, t, path = choices[j]
        log.append(dict(at=len(actions), s=s, j=j, picked=keys[j], scores=scores,
                        candidates=keys, xs=xs, name=name, target=t))
        history.append(keys[j])
        if any(step(a) for a in path):
            break
    return dict(task=task, initial=initial, actions=actions, log=log, frames=frames,
                success=int(success), cost=len(actions) if success else LIMIT)


def metric(r):
    names = [d['name'] for d in r['log']]
    return dict(kind=r['task'][0], seed=r['task'][1], success=r['success'], cost=r['cost'],
                steps=len(r['actions']), first_ball=int(names[:1] == ['ball']),
                opened=int('open' in names and (r['success'] or any(d['s'][3] for d in r['log']))),
                touches=int('ball' in names), fast=int(r['success'] and r['cost'] <= 30))

