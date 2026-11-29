# Model card (fixture)

### What the full suite shows

- **Against a random mover** the policy scores well.
- **Wide vs base at equal playouts** (800 each, GPU): no measurable
  difference.
- **Wide vs base at equal time:** on a T4, wide scores 55%; on the laptop CPU it loses
  18 of 20.

### What the ladders and the scaling curve show

- **800 to 1,600 playouts: +131 Elo (95% CI +35 to +229)**, fitted to both ladders together.
