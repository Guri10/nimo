"""Smoke tests for GridWorld."""

from nimo.environment import GridWorld


def test_move_blocked_by_boundary() -> None:
    g = GridWorld.from_layout(3, 3, walls=set(), robot=(0, 0), goal=(2, 2))
    r = g.step("north")
    assert r.observations == ["moved_north: blocked"]
    assert r.moved_successfully is False
    assert r.done is False


def test_move_blocked_by_internal_wall() -> None:
    g = GridWorld.from_layout(3, 3, walls={(1, 0)}, robot=(0, 0), goal=(2, 2))
    r = g.step("south")
    assert r.observations == ["moved_south: blocked"]
    assert r.moved_successfully is False


def test_move_success_updates_position() -> None:
    g = GridWorld.from_layout(3, 3, walls=set(), robot=(0, 0), goal=(2, 2))
    r = g.step("south")
    assert r.observations == ["moved_south: success"]
    assert r.moved_successfully is True
    r2 = g.step("north")
    assert "moved_north: success" in r2.observations


def test_destination_reached_ends_episode() -> None:
    g = GridWorld.from_layout(2, 2, walls=set(), robot=(0, 0), goal=(0, 1))
    r = g.step("east")
    assert r.observations == ["moved_east: success", "destination_reached"]
    assert r.done is True
    r2 = g.step("south")
    assert r2.done is True
    assert "already_done" in r2.observations[0]


def test_max_steps_appends_observation() -> None:
    g = GridWorld.from_layout(2, 2, walls=set(), robot=(0, 0), goal=(1, 1), max_steps=1)
    r = g.step("east")
    assert r.done is True
    assert "episode_ended: max_steps" in r.observations
    assert "destination_reached" not in "".join(r.observations)


def test_reset_random_always_reachable() -> None:
    for seed in range(50):
        g = GridWorld(rows=10, cols=10, seed=seed)
        obs = g.reset(seed=seed)
        assert len(obs) == 1
        assert "Episode started" in obs[0]
        assert g._walls is not None
        assert _reachable(g)


def test_reset_restores_custom_layout() -> None:
    g = GridWorld.from_layout(4, 4, walls={(2, 2)}, robot=(0, 0), goal=(3, 3))
    g.step("east")
    g.reset()
    assert g._robot == (0, 0)
    assert g._goal == (3, 3)


def test_invalid_direction_raises() -> None:
    g = GridWorld.from_layout(2, 2, walls=set(), robot=(0, 0), goal=(1, 1))
    try:
        g.step("up")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def _reachable(g: GridWorld) -> bool:
    from nimo.environment.grid_world import _bfs_reachable

    return _bfs_reachable(g.rows, g.cols, g._walls, g._robot, g._goal)
