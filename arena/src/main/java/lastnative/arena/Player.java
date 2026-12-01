package lastnative.arena;

import java.util.*;
import lastnative.core.Api.*;

/**
 * Scripted player. fighter mirrors tools/craftground/scenarios.py combat(): face the nearest visible Echo, close in, swing every 12 ticks in reach.
 * smart (v2) has a fuller body: attack cooldown, stamina-limited sprint and sprint-jump, strafing, shield, eating, knockback. It senses only
 * what it could see (FOV, line of sight, darkness) or hear (footsteps within 8 blocks) and picks one of 5 actions every 10 ticks (rule or learned).
 */
final class Player {
    static final int FIGHT = 0, RETREAT = 1, SPRINT = 2, BLOCK = 3, EAT = 4;

    final Arena a;
    final UUID uid;
    final String id;
    Vec pos, vel = Vec.ZERO;
    final Phys ph;
    double yaw, hp, food = 20, sat = 5, exh, wx, wz;
    boolean jumpReq;
    /** Echoes the sword sweep of this tick's hit also hits (1 damage each; Arena applies it). */
    final List<Echo> sweep = new ArrayList<>();
    boolean sprint, moving, swung, dead, escaped;
    /** Sneaking (a sneak-speed wish) or standing silent: the body makes no step sound. Reset every tick. */
    boolean sneak;
    final Deque<Vec> way = new ArrayDeque<>();
    long hurtUntil = Long.MIN_VALUE, lastHurtAt = Long.MIN_VALUE / 4;
    double lastHurt;
    // ---- v2 ----
    double hitDamage = -1, kb, stamina = 100, charge = 99, recent, goalDist = 1e9, blocks, dealtW, takenW, healW;
    /** Damage a raised shield soaked since the raider's last tick (learner reward, see ArenaConfig.blockReward). */
    double blockedW;
    boolean exhausted, blocking, lastBlock, jumping, logged = true;
    int foods, eatT, blockT, act, near0, kills, killsW, lootT, state0, act0, round;
    long decideAt, strafeFlip;
    Vec goal;
    final int[] mix = new int[5];
    Learn learn;
    // ---- gear / goap ----
    double dmg0, armor, tough, absorb, kbRes;
    int regenT, apples;
    boolean shieldOn;
    /** Logged off (base player): the body is parked far outside the room, invisible to the Echoes. */
    boolean absent;
    String tier = "config";
    PlayerGoap gp;
    /** Human limits (RealisticPlayer), null = off. now = tick of the running tick(). */
    final RealisticPlayer rp;
    long now;
    /** Tools (ArenaConfig.tools): arrows left, flint-and-steel uses left, ender pearls left, ticks the bow has been drawn, ticks burning, tick of the last in-fire damage, pearl in flight. */
    int arrows, fires, pearls, bowT, burnT; long fireAt = -1000; boolean pearlFlying;
    /** Gear tier (player side only): sword damage, armor points, toughness, shield, golden apples, knockback resistance. */
    record Gear(String name, double dmg, double armor, double tough, boolean shield, int apples, double kb) {}
    static final Gear[] TIERS = {new Gear("none", 4, 0, 0, false, 0, 0), new Gear("stone", 5, 7, 0, false, 0, 0), new Gear("iron", 6, 15, 0, true, 0, 0),
        new Gear("diamond", 7, 20, 8, true, 1, 0), new Gear("netherite", 8, 20, 12, true, 2, .1)};
    /** Tier of a round with gearPower scaling the gain over "none" (null for gear=config). */
    static Gear gear(ArenaConfig c, int round) {
        int i = switch (c.gear) {
            case "config" -> -1;
            case "sample" -> new Random(c.seed * 131 + round).nextInt(TIERS.length);
            case "progress" -> Math.min(TIERS.length - 1, (int) (TIERS.length * (double) round / Math.max(1, c.rounds)));
            default -> { int k = -1; for (int j = 0; j < TIERS.length; j++) if (TIERS[j].name().equals(c.gear)) k = j; if (k < 0) throw new IllegalArgumentException("unknown gear " + c.gear); yield k; }
        };
        if (i < 0) return null;
        Gear g = TIERS[i]; double gp = c.gearPower;
        return new Gear(g.name(), 4 + (g.dmg() - 4) * gp, g.armor() * gp, g.tough() * gp, g.shield() && gp > 0 && c.shield, (int) Math.round(g.apples() * gp), Math.min(1, g.kb() * gp));
    }

    Player(Arena a, UUID uid, Vec spawn, double yaw) { this.a = a; this.uid = uid; id = uid.toString(); ph = Phys.player(a.room, spawn); pos = ph.pos(); this.yaw = yaw; hp = a.c.playerHealth; foods = a.c.foods;
        Gear g = gear(a.c, a.round);
        dmg0 = g == null ? a.c.playerDamage : g.dmg(); armor = g == null ? a.c.playerArmor : g.armor(); tough = g == null ? a.c.playerToughness : g.tough();
        shieldOn = g == null ? a.c.shield : g.shield(); apples = g == null ? 0 : g.apples(); kbRes = g == null ? 0 : g.kb(); tier = g == null ? "config" : g.name();
        rp = RealisticPlayer.on(a.c) ? new RealisticPlayer(this) : null;
        if (a.c.player.equals("goap")) { // raider: spawns spawnDist from the target nest (round % territories) and loots it, as "smart"
            goal = a.room.nests[a.round % a.T]; round = a.round;
            Vec sp = null;
            for (int k = 0; k < 12 && (sp == null || !a.free(sp, goal)); k++) { // a standable pocket under canopy can be walled in: redraw until there is a way to the goal
                double ang = a.rng.nextDouble() * 2 * Math.PI;
                sp = a.cell(goal.add(Math.cos(ang) * a.c.spawnDist, 0, Math.sin(ang) * a.c.spawnDist));
            }
            ph.tp(sp); pos = ph.pos(); this.yaw = Math.toDegrees(Math.atan2(-(goal.x() - sp.x()), goal.z() - sp.z()));
            gp = new PlayerGoap(this);
        }
        if (a.c.tools) { arrows = a.c.bowOn() ? a.c.quiver : 0; fires = a.c.fireOn() ? a.c.fireUses : 0; pearls = a.c.pearlOn() ? a.c.pearls : 0; }
    }

    Vec look() { return new Vec(-Math.sin(Math.toRadians(yaw)), 0, Math.cos(Math.toRadians(yaw))); }

    PlayerTruth truth() {
        return new PlayerTruth(id, pos, vel, look(), moving ? lastnative.core.Api.Activity.FIGHT : lastnative.core.Api.Activity.STILL, true, false, false, false);
    }

    private Echo nearestVisible() {
        Echo best = null; double bd = 1e9;
        if (rp != null) { for (Echo e : rp.sense(now).vis()) if (e.pos.dist(pos) < bd) { bd = e.pos.dist(pos); best = e; } return best; }
        Vec eye = truth().eye(), lk = look();
        double cone = Math.cos(Math.toRadians(a.c.playerCone));
        for (Echo e : a.echoes) {
            if (e.hp <= 0) continue;
            Vec to = e.pos.add(0, .9, 0).sub(eye);
            double d = to.len();
            if (d > 64 || lk.dot(new Vec(to.x(), 0, to.z()).norm()) < cone || !a.room.visualClear(eye, e.body().eye())) continue;
            if (d < bd) { bd = d; best = e; }
        }
        return best;
    }

    /** One tick of the policy; returns the Echo hit by a swing this tick (or null). */
    Echo tick(long t) {
        now = t; swung = false; moving = false; sprint = false; sneak = false; hitDamage = -1; wx = wz = 0; jumpReq = false; sweep.clear();
        charge = Math.min(99, charge + 1);
        Vec before = pos;
        Echo hit = null;
        switch (a.c.player) {
            case "idle" -> { if (t % 40 == 0) yaw += a.rng.nextDouble() * 60 - 30; }
            case "wander" -> {
                if (way.isEmpty()) way.addAll(a.room.pathThrough(pos, a.room.clampIn(pos.add(a.rng.nextDouble() * 24 - 12, 0, a.rng.nextDouble() * 24 - 12))));
                follow(a.c.playerWalk);
            }
            case "flee" -> {
                Echo e = nearestVisible();
                if (e != null || !way.isEmpty()) {
                    if (way.isEmpty()) way.addAll(a.room.pathThrough(pos, a.room.exit));
                    sprint = food > 6; follow(sprint ? a.c.playerSprint : a.c.playerWalk);
                    if (Echo.flat(pos, a.room.exit) < 1.2) escaped = true;
                } else if (t % 20 == 0) yaw += 45;
            }
            case "smart" -> hit = smart(t);
            case "goap" -> hit = gp.tick(t);
            default -> { // fighter
                Echo e = nearestVisible();
                if (e == null) {
                    yaw += t % 90 < 60 ? 15 : -15;
                    if (t % 60 < 30) forward(a.c.playerWalk);
                } else {
                    double d = e.pos.dist(pos);
                    double want = Math.toDegrees(Math.atan2(-(e.pos.x() - pos.x()), e.pos.z() - pos.z()));
                    double err = ((want - yaw) % 360 + 540) % 360 - 180;
                    yaw += Math.max(-turnMax(), Math.min(turnMax(), err * a.c.playerTurnGain));
                    if (d > 2.2) { sprint = d > 6 && food > 6; forward(sprint ? a.c.playerSprint : a.c.playerWalk); }
                    if (d <= a.c.playerReach && t % a.c.playerSwing == 0) { hit = swing(e, sprint); if (a.c.playerAim && Math.abs(((want - yaw) % 360 + 540) % 360 - 180) > Math.toDegrees(Math.atan((a.cfg.bodyWidth / 2 + a.c.playerAimSlack) / Math.max(.3, d)))) { hit = null; kb = 0; hitDamage = -1; sweep.clear(); } }
                }
            }
        }
        if (absent) { moving = false; vel = Vec.ZERO; } else finish(before);
        return hit;
    }

    /** One Phys step with this tick's wish; fall damage, hunger (sprint / jump / swing exhaustion) and regeneration (food >= 18). */
    void finish(Vec before) {
        double n = Math.hypot(wx, wz);
        if (jumpReq && ph.ground && !ph.wet && sprint && n > 1e-6) { ph.vx += wx / n * .2; ph.vz += wz / n * .2; } // sprint-jump boost (none while wading: the water jump is only a swim push)
        boolean jumped = jumpReq && ph.ground;
        // head under water: hold space and swim up like a real player (the body only swam on a rare flee-jump, so a still player sank and drowned in a pit)
        ph.swimTo = a.room.liquid(pos.bx(), (int) Math.floor(pos.y() + ph.h * .9), pos.bz()) ? pos.y() + 1 : Double.NaN;
        double fd = ph.tick(wx, wz, jumpReq, Double.NaN);
        pos = ph.pos();
        vel = pos.sub(before);
        double flat = Math.hypot(vel.x(), vel.z());
        moving = flat > 1e-4;
        if (fd > 0) { hp -= fd; takenW += fd; recent += fd; exh += .1; if (hp <= 0) dead = true; }
        exh += (sprint ? .1 * flat : 0) + (jumped ? sprint ? .2 : .05 : 0);
        while (exh >= 4) { exh -= 4; if (sat > 0) sat = Math.max(0, sat - 1); else food = Math.max(0, food - 1); }
        if (food >= 18 && hp < a.c.playerHealth && !dead) hp = Math.min(a.c.playerHealth, hp + a.c.playerRegen);
        if (regenT > 0) { regenT--; if (regenT % 25 == 0 && !dead) hp = Math.min(a.c.playerHealth, hp + 1); } // golden apple: regeneration II
    }

    /** One swing at e: cooldown-scaled damage, crit when falling, sword sweep. */
    Echo swing(Echo e, boolean sprinting) {
        if (rp != null) { // the click comes a little late; a missed aim still swings (cooldown spent, swing sound)
            if (!rp.clickReady(charge, cd())) return null;
            if (!rp.aimHits(e)) { swung = true; charge = 0; exh += .1; return null; }
        }
        double f = Math.min(1, (charge + .5) / (a.c.weapon.equals("axe") ? 20 : 12.5)), d = wdmg() * (.2 + .8 * f * f);
        if (!ph.ground && ph.vy < 0 && f > .9 && !sprinting && !ph.wet && !ph.ladder) d *= 1.5; // critical hit
        if (a.c.weapon.equals("sword") && f > .9 && ph.ground && !sprinting) for (Echo o : a.echoes) if (o != e && o.hp > 0 && o.pos.dist(e.pos) < 1.0 + 1e-9) sweep.add(o);
        hitDamage = d; kb = sprinting ? 1.2 : .6; swung = true; charge = 0; exh += .1;
        return e;
    }

    // ================= v2 =================
    record Sense(List<Echo> vis, List<Echo> near, double nearest, Vec dir) {}

    Sense senseNow() {
        if (rp != null) return rp.sense(now);
        Vec lk = look(), eye = truth().eye();
        List<Echo> vis = new ArrayList<>(), near = new ArrayList<>();
        double nearest = 1e9, sx = 0, sz = 0; int n = 0;
        for (Echo e : a.echoes) {
            if (e.hp <= 0) continue;
            double d = Echo.flat(e.pos, pos);
            if (d > 64) continue;
            Vec to = new Vec(e.pos.x() - pos.x(), 0, e.pos.z() - pos.z()).norm();
            boolean see = d <= (a.room.isDark(e.pos) ? 12 : 64) && lk.dot(to) >= Math.cos(Math.toRadians(a.c.playerCone)) && a.room.visualClear(eye, e.body().eye());
            if (see) vis.add(e);
            if (see || d < 8) { // hears footsteps within 8 blocks: direction only
                near.add(e); nearest = Math.min(nearest, d);
                if (d < 14) { sx += to.x(); sz += to.z(); n++; }
            }
        }
        return new Sense(vis, near, nearest, n == 0 ? Vec.ZERO : new Vec(sx, 0, sz).norm());
    }

    private int state(Sense s) {
        double hp01 = hp / a.c.playerHealth;
        int crowd = (int) s.near.stream().filter(e -> Echo.flat(e.pos, pos) < 12).count();
        int[] b = {hp01 < .4 ? 0 : hp01 < .75 ? 1 : 2, s.nearest > 14 ? 0 : s.nearest > 5 ? 1 : 2, crowd == 0 ? 0 : crowd < 3 ? 1 : 2,
            stamina < 25 ? 0 : stamina < 60 ? 1 : 2, charge < cd() * .5 ? 0 : charge < cd() ? 1 : 2, recent < .5 ? 0 : recent < 6 ? 1 : 2, Math.min(2, foods), a.room.isDark(pos) ? 1 : 0, Math.min(2, kills)};
        int st = 0;
        for (int i = 0; i < b.length; i++) st = st * Learn.RADIX[i] + b[i];
        return st;
    }

    double cd() { return a.c.weapon.equals("axe") ? 20 : a.c.playerSwing; }
    double wdmg() { return a.c.weapon.equals("axe") ? dmg0 * 1.5 : dmg0; }
    private boolean allowed(int k) { return k == EAT ? foods > 0 && hp < a.c.playerHealth - 1 : k != BLOCK || shieldOn; }

    private int rule(Sense s) {
        double hp01 = hp / a.c.playerHealth;
        if (hp01 < .45 && foods > 0 && s.nearest > 7) return EAT;
        if (hp01 < .35 && s.nearest <= 14) return a.c.shield ? BLOCK : stamina > 30 ? SPRINT : FIGHT;
        return FIGHT;
    }

    /** Closes the decision window and logs state/action/good (net positive exchange). Boring windows (nobody near, nothing happened) are skipped. */
    void closeWindow(boolean died) {
        if (gp != null) { gp.endRound(died); return; }
        if (logged) return;
        logged = true;
        if (learn == null) return;
        double r = .6 * dealtW + 3 * killsW - 1.2 * takenW + .8 * healW - (died ? 15 : 0) + (takenW == 0 && near0 <= 8 && act0 != RETREAT && act0 != SPRINT ? .3 : 0); // fleeing earns no "safe" bonus: the goal is the loot
        if (near0 > 14 && takenW == 0 && dealtW == 0 && healW == 0 && !died) return;
        learn.log(state0, act0, r > 0);
    }

    private Echo smart(long t) {
        Sense s = senseNow();
        if (t >= decideAt) {
            closeWindow(false);
            state0 = state(s); near0 = (int) Math.min(99, s.nearest);
            int pick = rule(s);
            if (learn != null) {
                double eps = learn.frozen ? 0 : Math.max(.05, a.c.epsilon * Math.pow(.97, round));
                if (a.rng.nextDouble() < eps) pick = a.rng.nextInt(5);
                else if (learn.table != null) { pick = -1; float bs = -1; for (int k = 0; k < 5; k++) if (allowed(k) && learn.table[state0][k] > bs) { bs = learn.table[state0][k]; pick = k; } }
            }
            if (pick < 0 || !allowed(pick)) pick = FIGHT;
            if (pick != EAT) eatT = 0;
            act = act0 = pick; mix[act]++;
            dealtW = takenW = healW = 0; killsW = 0; logged = false;
            decideAt = t + 10;
        }
        recent *= .975;
        blocking = act == BLOCK && shieldOn;
        blockT = blocking ? blockT + 1 : 0;
        boolean wantSprint = false; Echo tgt = null, hit = null;
        for (Echo e : s.vis) if (tgt == null || Echo.flat(e.pos, pos) < Echo.flat(tgt.pos, pos)) tgt = e;
        Vec away = s.dir.len() < .1 ? look().mul(-1) : s.dir.mul(-1);
        jumping = false;
        switch (act) {
            case FIGHT, RETREAT -> {
                if (tgt != null || s.dir.len() > .1) {
                    Vec to = tgt != null ? new Vec(tgt.pos.x() - pos.x(), 0, tgt.pos.z() - pos.z()).norm() : s.dir;
                    turn(to);
                    double d = tgt != null ? Echo.flat(tgt.pos, pos) : 9;
                    if (act == RETREAT) move(away, a.c.playerWalk * .95);
                    else if (tgt != null && d > a.c.playerReach - .3) { wantSprint = d > 5 && !exhausted && food > 6; move(to, wantSprint ? a.c.playerSprint : a.c.playerWalk); }
                    else if (tgt != null) { if (t - strafeFlip > 25) strafeFlip = t; move(new Vec(-to.z(), 0, to.x()).mul(((t / 25) % 2 == 0 ? 1 : -1)), a.c.playerWalk * .9); }
                    if (tgt != null && d <= a.c.playerReach && Math.abs(angleTo(tgt)) < 35 && charge >= cd()) {
                        hit = swing(tgt, sprint || wantSprint);
                    }
                } else if (act == FIGHT && goal != null) advance(t);
            }
            case SPRINT -> {
                turn(away);
                boolean sp = !exhausted && stamina > 0 && food > 6;
                jumping = sp && stamina > 30;
                jumpReq = jumping;
                move(away, sp ? a.c.playerSprint : a.c.playerWalk);
                wantSprint = sp;
            }
            case BLOCK -> { if (tgt != null) turn(new Vec(tgt.pos.x() - pos.x(), 0, tgt.pos.z() - pos.z()).norm()); move(away, a.c.playerSneak); }
            case EAT -> { if (++eatT >= 32) { double g = Math.min(a.c.eatHeal, a.c.playerHealth - hp); hp += g; healW += g; foods--; eatT = 0; act = FIGHT; food = Math.min(20, food + 8); sat = Math.min(food, sat + 4.8); } }
            default -> { }
        }
        sprint = sprint || wantSprint;
        stamina = sprint ? stamina - (jumping ? 1.6 : 1) : Math.min(100, stamina + .6);
        if (stamina <= 0) exhausted = true; else if (exhausted && stamina >= 25) exhausted = false;
        // the GOAP player keeps its own loot clock (PlayerGoap.lootTime): with escape on, looting alone ends nothing, the round ends at the exit
        if (goal != null) { goalDist = Echo.flat(pos, goal); if (!(a.c.escape && gp != null)) lootT = goalDist < 4 ? lootT + 1 : 0; }
        return hit;
    }

    double angleTo(Echo e) {
        double want = Math.toDegrees(Math.atan2(-(e.pos.x() - pos.x()), e.pos.z() - pos.z()));
        return ((want - yaw) % 360 + 540) % 360 - 180;
    }

    void turn(Vec to) {
        double want = Math.toDegrees(Math.atan2(-to.x(), to.z())), err = ((want - yaw) % 360 + 540) % 360 - 180;
        yaw += Math.max(-turnMax(), Math.min(turnMax(), err * a.c.playerTurnGain));
    }

    double turnMax() { return rp == null ? a.c.playerTurnMax : rp.turnCap(a.c.playerTurnMax); }

    /** Wish for this tick: terminal speed on the ground in blocks/tick (Phys accelerates towards it). */
    void move(Vec dir, double speed) { sneak = speed <= a.c.playerSneak * 1.5; wx = dir.x() * speed / 20; wz = dir.z() * speed / 20; }

    /** Walk the A* path to the objective (the nest being raided), sprinting while stamina is above half. */
    private void advance(long t) {
        if (way.isEmpty() || t % 100 == 0) { way.clear(); way.addAll(a.room.pathThrough(pos, goal)); }
        sprint = !exhausted && stamina > 50 && goalDist > 8 && food > 6;
        follow(sprint ? a.c.playerSprint : a.c.playerWalk);
    }

    /** Knockback away from `from` with strength `kb` (MC: 0.4 horizontal, upward min(.4, vy/2 + .4)). */
    void knock(Vec from, double kb) { ph.knock(pos.x() - from.x(), pos.z() - from.z(), kb * (1 - kbRes)); }

    // ================= v1 =================
    /** Walk the path: drop waypoints within .35 (and 1.2 vertically), jump to a waypoint more than half a block up, face the way of travel. */
    void follow(double speed) {
        while (!way.isEmpty() && Echo.flat(way.peek(), pos) < .35 && Math.abs(way.peek().y() - pos.y()) < 1.2) way.poll();
        Vec w = way.peek();
        if (w == null) return;
        Vec d = new Vec(w.x() - pos.x(), 0, w.z() - pos.z()).norm();
        move(d, speed);
        if (w.y() > pos.y() + .5 && ph.ground) jumpReq = true;
        if (d.len() > 1e-6) { if (rp != null) turn(d); else yaw = Math.toDegrees(Math.atan2(-d.x(), d.z())); }
    }

    private void forward(double speed) { move(look(), speed); }

    /** Minecraft armour + toughness formula and the 10-tick hurt immunity (only a bigger blow tops up). Returns damage applied. */
    double hurt(double raw, long now) { return hurt(raw, now, null); }

    /** from != null lets a raised shield (up for 5+ ticks) block anything from the front half. */
    double hurt(double raw, long now, Vec from) {
        lastBlock = false;
        if (blocking && blockT >= 5 && from != null && look().dot(new Vec(from.x() - pos.x(), 0, from.z() - pos.z()).norm()) > .1) { lastBlock = true; blocks++; blockedW += raw; return 0; }
        double arm = armor, dmg = raw * (1 - Math.min(20, Math.max(arm / 5, arm - 4 * raw / (tough + 8))) / 25);
        double applied = now < hurtUntil ? Math.max(0, dmg - lastHurt) : dmg;
        if (applied <= 0) return 0;
        if (now >= hurtUntil) { hurtUntil = now + 10; lastHurt = dmg; } else lastHurt = dmg;
        double soak = Math.min(absorb, applied); absorb -= soak; // golden apple absorption soaks first
        hp -= applied - soak; takenW += applied; recent += applied;
        if (hp <= 0) dead = true;
        return applied;
    }
}
