"""exec_cal (Cfg.exec_cal): Echo execution timing measured from the Java Arena (arena ExecCalDump, env EXEC_CAL=1; spec section 7). Default path ignores this file.
Java: attackWindup 9 / attackRecovery 14 (combat.json); strike starts at 3D dist <= reach * attackStartFraction .95, lands at 3D dist <= reach + hitReachSlack .8;
Phys wet: horizontal wish x .5 (measured .50 run, .70 walk: surface hops), pillar = jump + place under the feet, 4.5 ticks per block (first at tick 6);
navigation.huntMaxDrop 1 = flow-field max drop (EchoCostProfile.maxFall); break stone 51 ticks = 7.5 s / echoBreakRate 3 (already exact)."""
WINDUP, RECOVERY = 9, 14
START_FRAC, HIT_SLACK = 0.95, 0.8
WATER_V = 0.55
PILLAR_TICKS = 5
MAX_FALL = 1
