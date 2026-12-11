"""A simple geometry-based teacher for validating PushT task signals."""

import numpy as np


def _segment_clearance(start, end, center):
    vector = end - start
    denominator = float(np.dot(vector, vector))
    if denominator < 1e-9:
        return float(np.linalg.norm(start - center))
    fraction = np.clip(np.dot(center - start, vector) / denominator, 0.0, 1.0)
    closest = start + fraction * vector
    return float(np.linalg.norm(closest - center))


def heuristic_action(
    env, info, speed_fraction=1.0, clearance_margin=12.0,
    waypoint_extra=20.0, contact_threshold=25.0,
):
    """Move toward the task-directed contact point, routing around the block."""
    agent = np.asarray(info["pos_agent"], dtype=np.float64)[:2]
    block = np.asarray(info["block_pose"], dtype=np.float64)[:2]
    target = np.asarray(info["desired_push_point"], dtype=np.float64)
    base = env.unwrapped

    vertices = []
    for shape in base.block.shapes:
        if hasattr(shape, "get_vertices"):
            vertices.extend(np.asarray(vertex, dtype=np.float64) for vertex in shape.get_vertices())
    block_radius = max((float(np.linalg.norm(v)) for v in vertices), default=55.0)
    agent_radius = max(
        (float(getattr(shape, "radius", 0.0)) for shape in base.agent.shapes),
        default=15.0,
    )
    clearance_radius = block_radius + agent_radius + clearance_margin

    direct_clearance = _segment_clearance(agent, target, block)
    waypoint = None
    target_distance = float(np.linalg.norm(target - agent))
    if direct_clearance < clearance_radius and target_distance > contact_threshold:
        path = target - agent
        norm = float(np.linalg.norm(path))
        if norm > 1e-6:
            perpendicular = np.array([-path[1], path[0]]) / norm
            candidates = [
                block + perpendicular * (clearance_radius + waypoint_extra),
                block - perpendicular * (clearance_radius + waypoint_extra),
            ]
            scored = []
            for candidate in candidates:
                first = _segment_clearance(agent, candidate, block)
                second = _segment_clearance(candidate, target, block)
                outside_penalty = np.linalg.norm(np.clip(candidate, 25, 487) - candidate)
                clearance_deficit = max(0.0, clearance_radius - first) + max(0.0, clearance_radius - second)
                score = (
                    np.linalg.norm(agent - candidate)
                    + np.linalg.norm(candidate - target)
                    + 5.0 * outside_penalty
                    + 20.0 * clearance_deficit
                )
                scored.append((score, candidate))
            candidate = min(scored, key=lambda item: item[0])[1]
            if np.linalg.norm(agent - candidate) > 12.0:
                waypoint = candidate

    if waypoint is None and target_distance <= contact_threshold:
        goal_direction = np.asarray(info["goal_pose"][:2], dtype=np.float64) - block
        goal_norm = float(np.linalg.norm(goal_direction))
        if goal_norm > 1e-6:
            # Once positioned behind the block, keep driving through the
            # contact point toward the goal instead of stopping at the surface.
            return (speed_fraction * goal_direction / goal_norm).astype(np.float32)

    destination = target if waypoint is None else waypoint
    direction = destination - agent
    distance = float(np.linalg.norm(direction))
    if distance < 1e-6:
        return np.zeros(2, dtype=np.float32)
    command = speed_fraction * direction / distance
    return np.clip(command, -1.0, 1.0).astype(np.float32)
