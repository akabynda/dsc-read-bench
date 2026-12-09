# 22 `jump`: jumps of the curve

Each curve gets `count` = [A, B] jumps (integers, 1 ≤ A ≤ B), each at a random place anywhere in the record, vertical, up or down at random, of `size` = [A, B] times the height of the curve's highest event, with 0 < A. Applied to the points recorded after the jump (the colder ones on cooling). The list `after` (stays, returns) says whether the curve stays at the new level or returns to the old one exponentially over `length` = [A, B] times the window's width, with 0 < A ≤ B < 1. Place, size, direction and kind are drawn for each jump.
