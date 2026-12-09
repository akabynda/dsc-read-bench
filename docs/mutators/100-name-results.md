# 100 `name-results`: numbers in curve names

Each curve's name, a lone curve's too (named first as `name-place` names it, unless another item has), is followed by a number of that curve with its unit, of the kind drawn from `number` for the plot: `mass` ("Sample A, m = 5.24 mg", its sample mass), `peak temperature` ("Sample A, Tm = 172 °C", the right answer for the top of one of its peaks drawn at random, Tc for a crystallization peak, in the unit of the temperature axis) or `heat` ("Sample A, ΔH = 45.2 J/g", that peak's right answer). The number of decimals is drawn from `decimals` = [A, B], 0 ≤ A ≤ B, once for the plot, and the number is written in the plot's number style. With temperature or heat, a curve without peaks keeps its name as it was.

The `label` column holds the name with its number wherever the name is drawn.
