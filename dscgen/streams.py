"""Random streams. Every random choice of a plot comes from one of these, so changing one part of the config does not
change what the others draw. A stream is numpy's default generator seeded with the plot seed and a fixed key.
Each function takes the scene's stream key, scene.key: the plot seed itself, or for panel p >= 1 of a figure on its
try t the list [seed, 11, p, t], which then takes the place of `seed` in every key below (knobs: [seed, 11, p, t, 2]).

  seed                  the base curve: params of event 0 of curve 0 (generator.draw_params), then the noise of curve 0
  [seed, 1]             sample mass (render.sample_mass_mg)
  [seed, 2]             base knob levels, in the order of gen_data.factors
  [seed, 3, k]          base knob k when the config narrows its list
  [seed, 4, i]          noise and baseline knobs of curve i >= 1
  [seed, 5, i, j]       type and params of event j of curve i; for event 0 of curve 0 only its redraws
  [seed, 6, i]          noise of curve i >= 1
  [seed, 7, i]          places of the events of curve i on plots with several events or curves
  [seed, 8]             layout of plots with several curves: steps, colors, legend, names
  [seed, 9, i]          sample mass of curve i >= 1
  [seed, 10, i, b]      noise of branch b of curve i
  [seed, 11, p, t]      panel p >= 1 of a figure, try t: that panel's key, its base stream and its streams' prefix
  [seed, 12, i]         order and conditional widths when the original widths on curve i cannot fit
  [seed, 100, stream_id]   values drawn by a mutator on its fixed stream
  [seed, 101, stream_id]   whether that mutator is applied to the plot (its p)
"""
import numpy as np


def _key(seed, *rest):
    """A stream's entropy: the plot seed (an int) or a panel's key (a list), then the stream's own numbers."""
    return [seed, *rest] if isinstance(seed, (int, np.integer)) else [*seed, *rest]


def panel_key(seed, panel, attempt):
    """The stream key of panel `panel` >= 1 of the figure of plot `seed`, on its try `attempt` (0, 1, ...)."""
    return [seed, 11, panel, attempt]


def base(seed):
    return np.random.default_rng(seed)


def mass(seed):
    """render.sample_mass_mg's stream, [seed, 1]."""
    return np.random.default_rng(_key(seed, 1))


def knobs(seed):
    return np.random.default_rng(_key(seed, 2))


def narrowed_knob(seed, k):
    return np.random.default_rng(_key(seed, 3, k))


def curve_knobs(seed, i):
    return np.random.default_rng(_key(seed, 4, i))


def event(seed, i, j):
    return np.random.default_rng(_key(seed, 5, i, j))


def noise(seed, i):
    return np.random.default_rng(_key(seed, 6, i))


def placement(seed, i):
    return np.random.default_rng(_key(seed, 7, i))


def widths(seed, i):
    return np.random.default_rng(_key(seed, 12, i))


def layout(seed):
    return np.random.default_rng(_key(seed, 8))


def curve_mass(seed, i):
    return np.random.default_rng(_key(seed, 9, i))


def branch_noise(seed, i, b):
    return np.random.default_rng(_key(seed, 10, i, b))


def mutator_values(seed, stream_id):
    return np.random.default_rng(_key(seed, 100, stream_id))


def mutator_applied(seed, stream_id):
    return np.random.default_rng(_key(seed, 101, stream_id))
