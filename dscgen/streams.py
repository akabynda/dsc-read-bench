"""Random streams. Every random choice of a plot comes from one of these, so changing one part of the config does not
change what the others draw. A stream is numpy's default generator seeded with the plot seed and a fixed key.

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
  [seed, 100, number]   values drawn by mutator `number`
  [seed, 101, number]   whether mutator `number` is applied to the plot (its p)
"""
import numpy as np


def base(seed):
    return np.random.default_rng(seed)


def knobs(seed):
    return np.random.default_rng([seed, 2])


def narrowed_knob(seed, k):
    return np.random.default_rng([seed, 3, k])


def curve_knobs(seed, i):
    return np.random.default_rng([seed, 4, i])


def event(seed, i, j):
    return np.random.default_rng([seed, 5, i, j])


def noise(seed, i):
    return np.random.default_rng([seed, 6, i])


def placement(seed, i):
    return np.random.default_rng([seed, 7, i])


def layout(seed):
    return np.random.default_rng([seed, 8])


def curve_mass(seed, i):
    return np.random.default_rng([seed, 9, i])


def branch_noise(seed, i, b):
    return np.random.default_rng([seed, 10, i, b])


def mutator_values(seed, number):
    return np.random.default_rng([seed, 100, number])


def mutator_applied(seed, number):
    return np.random.default_rng([seed, 101, number])
