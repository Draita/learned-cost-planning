package lastnative.arena;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import lastnative.core.Api.Vec;
import lastnative.goap.Goap;
import lastnative.goap.MoaCost;

/**
 * Arena raider on the shared planner Goap (pattern of lastnative.goap.NpcGoap). Facts are 10 bits (L atLoot hasLoot atExit threatSeen threatClose
 * surrounded lowHp hasFood safe); goals LOOT ESCAPE SURVIVE FIGHT; macro actions go_loot grab_loot go_exit go_cover engage kite break_los eat_safe
 * shelter run_away. Costs = situation x personality x (2 - MoaCost.factor) x UCB. A 7-move micro controller (rule prior x MoaCost.factor) runs
 * engage/kite. Learning is round level: every decision (macro and micro) gets a time-discounted return of the round's rewards, is labelled by the
 * sign of (return - running baseline of its action), and both MoaCost models are rebuilt every retrainEvery rounds (rule fallback when the 80/20
 * validation says the model is no better than chance). Own routing (danger-aware), flee cells, bridging, pillar, dig-in and barricade on Room.set.
 */
final class PlayerGoap {
    // ---- planner facts and actions ----
    static final int L = 1, AL = 2, HL = 4, AE = 8, TS = 16, TC = 32, SU = 64, LO = 128, HF = 256, SF = 512;
    static final List<String> ACTS = List.of("go_loot", "grab_loot", "go_exit", "go_cover", "engage", "kite", "break_los", "eat_safe", "shelter", "run_away");
    static final List<String> MICRO = List.of("approach", "strafe_l", "strafe_r", "back", "swing", "crit", "shield");
    static final int GO_LOOT = 0, GRAB = 1, GO_EXIT = 2, COVER = 3, ENGAGE = 4, KITE = 5, BREAK = 6, EAT = 7, SHELTER = 8, RUN = 9, MF = 8, UF = 12;
    /** Slot of Learn.ACT (fight retreat sprint block eat) each macro action is counted in for the Arena round row. */
    static final int[] BUCKET = {2, 2, 2, 1, 0, 1, 1, 4, 3, 1, 3, 3, 0, 1, 1, 3, 3, 1};
    // ---- v2 (c.playerV2): slot 8 = dig (was shelter), pillar and barricade appended as planner actions; 4 extra planner facts (blocks left, standing on stone); 4 extra learner features ----
    static final List<String> ACTS2 = List.of("go_loot", "grab_loot", "go_exit", "go_cover", "engage", "kite", "break_los", "eat_safe", "dig", "run_away", "pillar", "barricade",
        "shoot", "light_fire", "pearl", "fence", "door", "sneak_still");
    static final int PIL2 = 10, BARR2 = 11, SNEAK2 = 17, MF2 = 50, BL2 = 1024, BL3 = 2048, BL4 = 4096, ST = 8192;
    /** Tools (ArenaConfig.tools, v2 only): slots 12-16 of ACTS2 = bow, flint and steel, ender pearl, place fences, place a door; planner facts: arrows left, fire uses left, pearl available, may place fences / doors.
     *  Never set with tools off, so those actions are never applicable then. */
    static final int SHOOT2 = 12, FIRE2 = 13, PEARL2 = 14, FENCE2 = 15, DOOR2 = 16, AR = 1 << 14, FU = 1 << 15, PE = 1 << 16, FN = 1 << 17;
    /** Learnable log-scales (v2): each hand-set number below is a prior x exp(theta); theta is learned per world (Brain.theta). */
    static final int TH_SU_LO = 0, TH_SU_SU = 1, TH_SU_TC = 2, TH_FI_TC = 3, TH_ESC = 4, TH_COST = 5 /* 12 actions */, TH_URG_RATE = 17, TH_URG_CAP = 18, TH_LOW_HP = 19, TH_SEAL_EAT = 20,
        TH_HOLD = 21, TH_LEAVE = 22, TH_SPRINT_D = 23, TH_JUMP = 24, TH_STAM = 25, TH_MICRO = 26 /* 7 micro priors */, TH_ABORT = 33, TH_COST_X = 34 /* cost scales of the 5 tool actions and sneak_still */, TH_EXITW = 40 /* weight of the exit bearing in flee-cell scoring */, TH_N = 41, TH_LEGACY = 34;
    /** Cost scale index of planner action i. */
    static int thCost(int i) { return i < 12 ? TH_COST + i : TH_COST_X + i - 12; }
    static double[] pad(double[] c) { return c.length >= ACTS2.size() ? c : Arrays.copyOf(c, ACTS2.size()); }

    static List<String> acts(ArenaConfig c) { return c.playerV2 ? ACTS2 : ACTS; }

    static List<Goap.Action<Integer>> actions2(double[] c) {
        c = pad(c);
        var l = new ArrayList<>(actions(c));
        int gone = TS | TC | SU | AL | AE;
        l.set(SHELTER, act("dig", TS | BL3 | ST, TC, SF, gone, c[8]));
        l.add(act("pillar", TS | BL4, 0, SF, gone, c[10]));
        l.add(act("barricade", TS | BL2, 0, SF, gone, c[11]));
        l.add(act("shoot", TS | AR, 0, SF, TS | TC | SU, c[SHOOT2]));
        l.add(act("light_fire", TS | FU, 0, SF, gone, c[FIRE2]));
        l.add(act("pearl", TS | PE, 0, SF, gone, c[PEARL2]));
        l.add(act("fence", TS | FN, 0, SF, gone, c[FENCE2]));
        l.add(act("door", TS | FN, 0, SF, gone, c[DOOR2]));
        l.add(act("sneak_still", TS, 0, SF, gone, c[SNEAK2]));
        return List.copyOf(l);
    }

    static Goap.Plan<Integer> plan2(int facts, double[] prio, double[] costs) { return Goap.plan(facts, goals(prio), actions2(costs), s -> 1.0, 6, 300, 50_000_000L); }
    /** Planner cost counters over all arenas of the JVM (plan calls, child states, wall ns, v2 passes cut by the clock / by the node cap, plan calls with a clock cut, sum of the depth returned). */
    static final java.util.concurrent.atomic.AtomicLong[] PS = new java.util.concurrent.atomic.AtomicLong[10];
    static { for (int i = 0; i < PS.length; i++) PS[i] = new java.util.concurrent.atomic.AtomicLong(); }
    static final int PS_PLANS = 0, PS_CHILDREN = 1, PS_NANOS = 2, PS_CUT = 3, PS_NODECAP = 4, PS_TIMEOUTS = 5, PS_DEPTH = 6, PS_PASSES = 7, PS_LEARN = 8, PS_ADV = 9;
    static void psReset() { for (var x : PS) x.set(0); }
    static String psReport() {
        double n = Math.max(1, PS[PS_PLANS].get());
        return String.format("plans=%d children/plan=%.0f ms/plan=%.3f passes/plan=%.2f depth/plan=%.2f cutPasses=%d nodeCapPasses=%d timeoutPlans=%d learnMs=%.0f advMs=%.0f", PS[PS_PLANS].get(), PS[PS_CHILDREN].get() / n, PS[PS_NANOS].get() / n / 1e6,
            PS[PS_PASSES].get() / n, PS[PS_DEPTH].get() / n, PS[PS_CUT].get(), PS[PS_NODECAP].get(), PS[PS_TIMEOUTS].get(), PS[PS_LEARN].get() / 1e6, PS[PS_ADV].get() / 1e6);
    }

    /** Beam widths from a comma list: entry k = how many actions step k+2 may choose from; the last entry repeats. */
    static int[] beams(String s) {
        String[] t = s.trim().split("\\s*,\\s*");
        int[] b = new int[t.length];
        for (int i = 0; i < b.length; i++) b[i] = Math.max(1, Integer.parseInt(t[i]));
        return b;
    }

    /**
     * v2 planner: passes of 1 .. c.pMaxSteps macro steps on the shared Goap.Search, best-first inside each. Step 1 tries every applicable action, step k+1 only the best beam[k] of
     * them, ranked once per call: by the learner's factor (higher first, planner cost breaks ties) when rank != null (the macro model is trusted), else by planner cost alone.
     * Returns the plan of the deepest pass that finished (clock never cut it); never a partial deeper pass. Only when not even pass 1 finished is its partial result returned.
     * ms = wall clock for all passes together, nodes = node cap per pass.
     */
    static Goap.Plan<Integer> planDeep(int facts, double[] prio, double[] costs0, int maxSteps, int[] beam, int nodes, double ms, double[] rank) {
        long t0 = System.nanoTime(), deadline = t0 + (long) (ms * 1e6);
        final double[] costs = pad(costs0);
        var acts = actions2(costs);
        var goals = goals(prio);
        Integer[] ord = new Integer[acts.size()];
        for (int i = 0; i < ord.length; i++) ord[i] = i;
        Arrays.sort(ord, Comparator.comparingDouble((Integer i) -> rank != null ? -rank[i] : costs[i]).thenComparingDouble(i -> costs[i]));
        Map<Integer, List<Goap.Action<Integer>>> cache = new HashMap<>();
        Goap.DepthExpander<Integer> ex = (s, d) -> {
            if (d == 0) return acts;
            return cache.computeIfAbsent(s * 8 + Math.min(d, 7), key -> {
                int k = beam[Math.min(d - 1, beam.length - 1)], n = 0;
                Set<Integer> take = new HashSet<>();
                for (int i : ord) if (acts.get(i).pre().test(s)) { if (n++ >= k) break; take.add(i); }
                if (n <= k) return acts;
                List<Goap.Action<Integer>> out = new ArrayList<>();
                for (int i = 0; i < acts.size(); i++) if (take.contains(i)) out.add(acts.get(i));
                return out;
            });
        };
        Goap.Plan<Integer> done = null;
        int doneDepth = 0, passes = 0;
        long children = 0, cut = 0, capped = 0;
        boolean timeout = false;
        for (int d = 1; d <= maxSteps; d++) {
            var se = new Goap.Search<>(facts, goals, acts, s -> 1.0, d, nodes, null, false).byDepth(ex);
            boolean fin = se.run(Math.max(0, deadline - System.nanoTime()));
            children += se.children; passes++;
            if (!fin) { cut++; timeout = true; if (done == null) { done = se.best; doneDepth = d; } break; }
            if (se.bounded) capped++;
            if (se.best != null) { done = se.best; doneDepth = d; }
        }
        PS[PS_PLANS].incrementAndGet(); PS[PS_CHILDREN].addAndGet(children); PS[PS_NANOS].addAndGet(System.nanoTime() - t0); PS[PS_CUT].addAndGet(cut); PS[PS_NODECAP].addAndGet(capped);
        if (timeout) PS[PS_TIMEOUTS].incrementAndGet();
        PS[PS_DEPTH].addAndGet(doneDepth); PS[PS_PASSES].addAndGet(passes);
        return done;
    }

    static final String[] PERS = {"fighter", "survivor", "looter", "turtle"};
    /** Goal base priorities LOOT, ESCAPE, SURVIVE, FIGHT per personality. */
    static final Map<String, double[]> PRIO = Map.of("fighter", new double[] {20, 20, 12, 26}, "survivor", new double[] {18, 24, 30, 6}, "looter", new double[] {30, 26, 14, 4},
        "turtle", new double[] {16, 22, 34, 6}, "mixed", new double[] {20, 22, 20, 12}, "base", new double[] {18, 22, 24, 10});
    /** Action cost multipliers in ACTS order per personality. */
    static final Map<String, double[]> MULT = Map.of("fighter", new double[] {1, 1, 1, 1.2, .5, 1.2, 1.1, 1, 1.5, 1.2}, "survivor", new double[] {1, 1, 1, .8, 1.6, 1, .6, .8, 1, .7},
        "looter", new double[] {.8, .6, .8, 1.2, 1.4, 1, 1, 1, 1.3, 1}, "turtle", new double[] {1.3, 1, 1.2, .6, 1.5, 1.2, 1, .8, .5, 1.1}, "mixed", new double[] {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, "base", new double[] {1, 1, 1, 1, 1, 1, 1, 1, 1, 1});

    static Goap.Action<Integer> act(String n, int req, int forb, int set, int clr, double c) { return new Goap.Action<>(n, s -> (s & req) == req && (s & forb) == 0, s -> (s & ~clr) | set, s -> c); }

    static List<Goap.Action<Integer>> actions(double[] c) {
        int away = AL | AE, gone = TS | TC | SU | away;
        return List.of(act("go_loot", L, AL | HL, AL, AE, c[0]), act("grab_loot", AL, HL, HL, 0, c[1]), act("go_exit", HL, AE, AE, AL, c[2]),
            act("go_cover", TS, TC, SF, gone, c[3]),
            new Goap.Action<>("engage", s -> (s & TS) != 0 && ((s & SU) == 0 || (s & LO) == 0), s -> (s & ~(TS | TC | SU)) | SF, s -> c[4]),
            act("kite", TC, SU, 0, TC, c[5]), act("break_los", TS, 0, SF, gone, c[6]), act("eat_safe", LO | HF, TC, 0, LO, c[7]),
            act("shelter", TS, 0, SF, gone, c[8]), act("run_away", TS, SU, SF, gone, c[9]));
    }

    static List<Goap.Goal<Integer>> goals(double[] p) {
        return List.of(new Goap.Goal<>("LOOT", p[0], s -> (s & HL) != 0), new Goap.Goal<>("ESCAPE", p[1], s -> (s & HL) != 0 && (s & AE) != 0),
            new Goap.Goal<>("SURVIVE", p[2], s -> (s & SF) != 0 && (s & LO) == 0), new Goap.Goal<>("FIGHT", p[3], s -> (s & TS) == 0));
    }

    /** Goal priorities of this situation: survival grows with low hp / being surrounded / a close threat, escape once the loot is held. */
    static double[] prio(String pers, int s, boolean escape) { return prio(pers, s, escape, null); }

    /** w = v2 learned scales (exp theta) of the hand-set modifiers, null = the priors. */
    static double[] prio(String pers, int s, boolean escape, double[] w) {
        double[] b = PRIO.get(pers).clone();
        b[2] *= 1 + (has(s, LO) ? 1.2 * k(w, TH_SU_LO) : 0) + (has(s, SU) ? .6 * k(w, TH_SU_SU) : 0) + (has(s, TC) ? .3 * k(w, TH_SU_TC) : 0);
        b[3] *= 1 + (has(s, TC) ? .3 * k(w, TH_FI_TC) : 0);
        if (has(s, HL)) b[1] *= w == null ? 1.4 : 1 + .4 * w[TH_ESC];
        if (!escape) b[1] = 0;
        return b;
    }

    static boolean has(int s, int bit) { return (s & bit) != 0; }

    static double k(double[] w, int i) { return w == null ? 1 : w[i]; }

    /** Base costs (about seconds): travel time, fight cost grows with the foes and low hp, shelter needs blocks. */
    static double[] baseCosts(double dLoot, double dExit, double foes, boolean lowHp, int blocks, double dangLoot, double dangExit, double lootSecs) {
        return new double[] {Math.max(.5, dLoot / 5.5) + 2 * dangLoot, 1 + .25 * lootSecs, Math.max(.5, dExit / 5.5) + 2 * dangExit, 3, 2 + 2.2 * foes + (lowHp ? 5 : 0), 3, 3.5, 2.5, blocks >= 2 ? 7 : 1000, 4};
    }

    /** One plan on the shared planner (null = every goal done or none reachable). */
    static Goap.Plan<Integer> plan(int facts, double[] prio, double[] costs) {
        long t0 = System.nanoTime();
        var st = new Goap.Stats<Integer>();
        var r = Goap.plan(facts, goals(prio), actions(costs), s -> 1.0, 6, 300, 50_000_000L, st);
        PS[PS_PLANS].incrementAndGet(); PS[PS_CHILDREN].addAndGet(st.children); PS[PS_NANOS].addAndGet(System.nanoTime() - t0); if (st.timedOut) PS[PS_TIMEOUTS].incrementAndGet();
        return r;
    }

    // ---- round-level credit ----
    /** Discounted return per decision: sum of the events r_k at t_k >= t times g^(t_k - t); g = gamma^(1/20) per tick (gamma per 20-tick decision). Events sorted by tick. */
    static double[] returns(long[] at, long[] et, double[] er, double gamma) {
        double g = Math.pow(gamma, 1 / 20.0);
        double[] suf = new double[et.length + 1], out = new double[at.length];
        for (int k = et.length - 1; k >= 0; k--) suf[k] = suf[k + 1] + er[k] * Math.pow(g, et[k]);
        int k = 0;
        for (int i = 0; i < at.length; i++) { while (k < et.length && et[k] < at[i]) k++; out[i] = suf[k] * Math.pow(g, -at[i]); }
        return out;
    }

    /** Advantage sign: a decision is good when its return beats the running baseline of its own action. */
    static boolean[] label(int[] act, long[] at, long[] et, double[] er, double gamma, double[] base) {
        double[] g = returns(at, et, er, gamma);
        boolean[] ok = new boolean[act.length];
        for (int i = 0; i < ok.length; i++) ok[i] = g[i] > base[act[i]];
        return ok;
    }

    // ---- learned state (per Arena, kept across rounds; PlayerGoap itself is one round) ----
    record Row(int a, float[] x, boolean good) {}
    static final class Mod { final MoaCost macro, micro; Mod(MoaCost a, MoaCost b) { macro = a; micro = b; } }
    record Snap(Mod mod, double[] mb, double[] ub, int[] mn, int[] un, List<Row> mrows, List<Row> urows, int rounds, int version, double[] th, double[] rs, Value mv, Value uv) {}

    static final Map<Arena, Brain> BRAINS = Collections.synchronizedMap(new WeakHashMap<>());
    static Brain brain(Arena a) { return BRAINS.computeIfAbsent(a, k -> new Brain(a.c)); }

    static final class Brain extends lastnative.agent.AgentBrain {
        final ArenaConfig c;
        final Random rng;
        Mod mod = new Mod(null, null);
        double[] mb, ub = new double[MICRO.size()];
        int[] mn, un = new int[MICRO.size()];
        /** v2: learned log-scales of the hand-set weights (prior = 0) and the running round-return stats {mean, variance, n}. */
        double[] theta = new double[TH_N], rs = new double[3];
        List<Row> mrows = new ArrayList<>(), urows = new ArrayList<>();
        int rounds, version, mdec;
        boolean frozen;
        final List<Snap> league = new ArrayList<>();
        private boolean header;
        /** v2 + -Darena.playerModel=<file>: the macro learner (moa, inherited) carries that CatBoost model with this world's live residual correction (advice() null = MoaCost as before). */
        final String modelName;
        private Path pjournal;
        Path palt;
        int altRows;

        Brain(ArenaConfig c) {
            this.c = c; mb = new double[acts(c).size()]; mn = new int[acts(c).size()]; rng = new Random(c.seed * 31 + 11); frozen = c.frozen;
            String pm = null;
            if (c.playerV2) {
                pm = System.getProperty("arena.playerModel");
                // -Darena.playerModels=a.json,b.json -Darena.playerLeague=<share>: that share of worlds (by seed) plays a random older model instead of the current one
                String older = System.getProperty("arena.playerModels");
                double share = Double.parseDouble(System.getProperty("arena.playerLeague", "0"));
                if (share > 0 && older != null && !older.isBlank()) {
                    Random lr = new Random(c.seed * 7919 + 3);
                    String[] all = older.split(",");
                    if (lr.nextDouble() < share) pm = all[lr.nextInt(all.length)];
                }
            }
            var adv = PlayerSchema.advice(pm);
            modelName = adv == null ? "" : Path.of(pm).getFileName().toString();
            if (adv != null) { moa = PlayerSchema.carrier(adv); mod = new Mod(moa, null); }
            String pd = c.playerV2 ? System.getProperty("arena.playerDir") : null;
            if (pd != null) { pjournal = Path.of(pd, c.variant + "-" + c.seed, PlayerSchema.JOURNAL); palt = pjournal.resolveSibling(PlayerSchema.ALT_JOURNAL); }
        }

        double eps() { return frozen || !c.pLearn ? 0 : Math.max(.03, c.epsilon * Math.pow(c.epsDecay, rounds)); }

        /** Deep copy of everything learned (the models are rebuilt, never mutated, so they are shared). */
        Snap snapshot() { return new Snap(mod, mb.clone(), ub.clone(), mn.clone(), un.clone(), List.copyOf(mrows), List.copyOf(urows), rounds, version, theta.clone(), rs.clone(), mv == null ? null : mv.copy(), uv == null ? null : uv.copy()); }

        void restore(Snap s) {
            mod = s.mod(); mb = s.mb().clone(); ub = s.ub().clone(); mn = s.mn().clone(); un = s.un().clone();
            mrows = new ArrayList<>(s.mrows()); urows = new ArrayList<>(s.urows()); rounds = s.rounds(); version = s.version(); theta = s.th().clone(); rs = s.rs().clone(); mv = s.mv() == null ? null : s.mv().copy(); uv = s.uv() == null ? null : s.uv().copy();
        }

        /** Learned time-in-round values (macro, micro decisions): the baseline a decision's return is compared with. */
        Value mv, uv;

        void absorb(int[] act, long[] at, long[] et, double[] er, float[][] x, double gamma, List<Row> rows, double[] base, int[] cnt) {
            if (act.length == 0) return;
            double[] g = returns(at, et, er, gamma);
            // label = the decision's short return (gamma = pGamma) beat this world's learned time-in-round value V(t), centred within the round. The old baseline
            // (round mean + running per-action mean) left the label "how early in the round" (first decile .73 good, last .24) and a per-world label rate from .15
            // to .84: neither is in x, so held-out worlds scored below the constant. A V over x as well, fit per world, residualises x away (held-out AUC < .5).
            boolean macro = rows == mrows;
            Value v = macro ? mv : uv;
            if (v == null) { v = new Value(); if (macro) mv = v; else uv = v; }
            double[] vs = new double[act.length];
            for (int i = 0; i < act.length; i++) v.fit((at[i] - at[0]) / (double) c.roundTicks, g[i]);
            double m = 0;
            for (int i = 0; i < act.length; i++) { vs[i] = v.v((at[i] - at[0]) / (double) c.roundTicks); m += (g[i] - vs[i]) / act.length; }
            for (int i = 0; i < act.length; i++) { vs[i] += m; rows.add(new Row(act[i], x[i], g[i] > vs[i])); }
            if (rows.size() > 8000) rows.subList(0, 2000).clear();
        }

        void retrain() { mod = new Mod(advice() != null ? mod.macro : fit(mrows, acts(c), c.playerV2 ? MF2 : MF), fit(urows, MICRO, UF)); version++; }

        /** A macro attempt closed: the live residual correction learns its immediate label. */
        void learnAttempt(String kind, float[] x, boolean ok) { settle(kind, dbl(x), ok); }

        /** This round's scored macro attempts (v2): the MoaCost fallback learns their long-horizon labels, and (-Darena.playerDir) an append-only training
         *  journal gets them (MoaCost row format, one row per attempt; never rotated, unlike a MoaCost window). base = tick the round began. */
        void attempts(List<Att> as, long base) {
            StringBuilder sb = pjournal == null ? null : new StringBuilder();
            for (Att o : as) {
                boolean ok = o.late >= .5 ? true : o.late <= -.5 ? false : o.ok;
                mrows.add(new Row(o.a, o.x, ok));
                if (sb == null) continue;
                var j = row(1, ACTS2.get(o.a), o.x, ok);
                j.addProperty("run", c.variant + "-" + c.seed); j.addProperty("round", rounds); j.addProperty("model", modelName);
                j.addProperty("t", o.t0 - base); j.addProperty("t_end", o.t1 - base); j.addProperty("value", (float) o.value); j.addProperty("loss", (float) o.loss);
                j.addProperty("live", o.ok ? "SUCCESS" : "FAILURE"); j.addProperty("late", (float) o.late);
                j.addProperty("explore", o.explore); j.addProperty("propensity", (float) o.prop);
                sb.append(j).append('\n');
            }
            if (mrows.size() > 8000) mrows.subList(0, 2000).clear();
            if (sb == null || sb.isEmpty()) return;
            try {
                Files.createDirectories(pjournal.getParent());
                Files.writeString(pjournal, sb, java.nio.charset.StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } catch (IOException e) { /* a lost round only costs data points */ }
        }

        /** Appends alternative rows to the alt journal, cut to the newest segment (.1) every ALT_MAX rows. */
        void writeAlt(StringBuilder sb) {
            if (palt == null || sb.isEmpty()) return;
            try {
                Files.createDirectories(palt.getParent());
                if (altRows >= ALT_MAX && Files.exists(palt)) { Files.move(palt, palt.resolveSibling(palt.getFileName() + ".1"), StandardCopyOption.REPLACE_EXISTING); altRows = 0; }
                Files.writeString(palt, sb, java.nio.charset.StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } catch (IOException e) { /* a lost round only costs data points */ }
        }

        static final int ALT_MAX = 150_000;

        static MoaCost fit(List<Row> rows, List<String> names, int nf) {
            int n = rows.size(), cut = n * 4 / 5;
            if (n < 200) return null;
            MoaCost m = new MoaCost(null, names, nf);
            for (int i = 0; i < cut; i++) { Row r = rows.get(i); m.learn(names.get(r.a()), dbl(r.x()), r.good()); }
            int tp = 0, tn = 0, p = 0, q = 0;
            for (int i = cut; i < n; i++) {
                Row r = rows.get(i); String an = names.get(r.a());
                boolean pred = m.p(an, dbl(r.x())) > m.rate(an);
                if (r.good()) { p++; if (pred) tp++; } else { q++; if (!pred) tn++; }
            }
            if (p < 5 || q < 5) return null;
            return (tp / (double) p + tn / (double) q) / 2 > .52 ? m : null; // validation worse than chance: rule fallback
        }

        void csv(String row, String head) {
            String out = System.getProperty("arena.out");
            if (out == null) return;
            try {
                Path f = Path.of(out, "goap", c.variant + "-" + c.seed + ".csv");
                Files.createDirectories(f.getParent());
                if (!header) { Files.writeString(f, head + "\n"); header = true; }
                Files.writeString(f, row + "\n", StandardOpenOption.APPEND);
            } catch (IOException e) { /* a lost row only costs a data point */ }
        }
    }

    /** A world's value of a decision by time in round t (0..1): V(t) = w . (1, t, t^2), recursive least squares with forgetting (memory ~ 1 / (1 - LAMBDA) decisions). */
    static final class Value {
        static final double LAMBDA = .9998, P0 = 100;
        final double[] w = new double[3], z = new double[3], pz = new double[3];
        final double[][] P = new double[3][3];
        Value() { for (int i = 0; i < 3; i++) P[i][i] = P0; }
        private double[] z(double t) { z[0] = 1; z[1] = t; z[2] = t * t; return z; }
        double v(double t) { z(t); return w[0] + w[1] * z[1] + w[2] * z[2]; }
        void fit(double t, double g) {
            double e = g - v(t), den = LAMBDA;
            for (int i = 0; i < 3; i++) { pz[i] = P[i][0] * z[0] + P[i][1] * z[1] + P[i][2] * z[2]; den += z[i] * pz[i]; }
            for (int i = 0; i < 3; i++) { w[i] += pz[i] / den * e; for (int j = 0; j < 3; j++) P[i][j] = (P[i][j] - pz[i] * pz[j] / den) / LAMBDA; }
        }
        Value copy() { Value c = new Value(); System.arraycopy(w, 0, c.w, 0, 3); for (int i = 0; i < 3; i++) System.arraycopy(P[i], 0, c.P[i], 0, 3); return c; }
    }

    static double[] dbl(float[] x) { double[] d = new double[x.length]; for (int i = 0; i < d.length; i++) d[i] = x[i]; return d; }
    static float[] flt(double... x) { float[] f = new float[x.length]; for (int i = 0; i < f.length; i++) f[i] = (float) x[i]; return f; }

    // ---- one round ----
    static final class Th { Echo e; Vec pos; long seen; boolean vis, lastVis; double hp = 1; }
    record Dec(long t, int a, float[] x) {}

    final Player p;
    final Arena a;
    final ArenaConfig c;
    final Brain br;
    final Mod use;
    final boolean learning, leagueRound;
    final String pers;
    /** personality=base: the home-base controller (null otherwise). */
    final PlayerBase bb;
    final double[] mult;
    final Map<Echo, Th> known = new IdentityHashMap<>();
    final List<Th> active = new ArrayList<>();
    final List<Dec> mDec = new ArrayList<>(), uDec = new ArrayList<>();
    final List<Long> evT = new ArrayList<>();
    final List<Double> evR = new ArrayList<>();
    final List<int[]> changes = new ArrayList<>();
    final Deque<int[]> bridged = new ArrayDeque<>();
    final int[] mixA, mixU = new int[MICRO.size()];
    final boolean v2;
    /** v2: this round's scales exp(theta + eps) (all 1 in v1) and the perturbation eps (null when not learning). */
    final double[] wt = new double[TH_N];
    double[] eps;
    /** v2: round return (real events only), tick the nearest Echo came within 9 (-1 = none close), end tick of the last shelter and whether it was a barricade. */
    double roundR;
    long closeSince = -1, shEnd = -1;
    boolean shWasBarr;
    long shDecideAt;
    Player.Sense sense;
    /** Rings of the nearest-Echo distance (16 ticks) and own hp (128 ticks): closing speed and hp trend. */
    final double[] ndH = new double[16], hpH = new double[128];
    long tick, lootTime, nextPlan, tLoot = -1, mAt, placeAt, burnAt, repathAt, forceUntil, evadeAt, holdUntil, digAt;
    int st, cur = -1, mAct, blocksLeft, placed, eatT, shMode = -1, shPhase, shBase, shN, forced = -1;
    boolean hasLoot, ended, flipped;
    double nd = 99, ndNow = 99, dLoot, dExit, prevD = 99, dealtSum, takenSum;
    Vec routeTo, evadeTo;
    long sideUntil; int side = 1, climbY = Integer.MIN_VALUE; // walk(): stuck recovery
    long climbAt; int climbFrom; // walk(): last tick the stuck-climb rose, and the height it had then
    float[] curX;
    /** v2 shelter watch: last tick the shelter made progress (height, phase, blocks, posts), what it had then, damage taken in it (share of max hp), tick it broke / stalled, tick of the last hit from range. */
    long shProgAt, shFailAt = -1, rangedAt = -1;
    int shProgY, shProgPhase, shProgPlaced, shProgN;
    double shHit;

    // ---- per-macro attempts (v2, learning): the HuntBrain TRIAL pattern. One attempt per macro kind at most every TRIAL_GAP ticks, scored TRIAL ticks later
    // by its own success test minus what it cost: value = (worked ? 1 : NOMISS) - LOSS_W x (health lost in the window, a death = 1); SUCCESS when value >= GOOD.
    // Round end adds long-horizon credit: a cheap failure followed by the loot / the escape within LONG ticks counts (late = .5^(dt / LONG_HALF)); a success
    // followed by the player's death within DIE_AFTER ticks does not. The live correction learns the immediate label, the journal the long-horizon one.
    static final int EXPLORE_HOLD = 60, SWITCH_MIN = 30, TRIAL = 200, TRIAL_GAP = 100, LONG = 1200, LONG_HALF = 600, DIE_AFTER = 400, STALL = 40;
    static final double LOSS_W = 1.5, GOOD = .5, NOMISS = .1;
    static final class Att {
        final int a; final float[] x; final long t0; final double prop, d0; final int food0; final boolean explore;
        double loss, dealt, healed, kills, value, late, nd0; boolean got, ok; long t1 = -1;
        Att(int a, float[] x, long t0, double prop, boolean explore, double d0, int food0) { this.a = a; this.x = x; this.t0 = t0; this.prop = prop; this.explore = explore; this.d0 = d0; this.nd0 = d0; this.food0 = food0; }
    }
    final List<Att> open = new ArrayList<>(), closed = new ArrayList<>();
    final long[] triedAt = new long[ACTS2.size()];
    /** (tick, macro) at every change of the running macro, and the explored macro being carried. */
    final List<long[]> pathLog = new ArrayList<>();
    long exploreUntil = -1; int exploreAct = -1;

    PlayerGoap(Player p) {
        this.p = p; a = p.a; c = a.c; br = brain(a);
        Snap snap = c.league && !br.league.isEmpty() && br.rng.nextDouble() < c.leagueP ? br.league.get(br.rng.nextInt(br.league.size())) : null;
        leagueRound = snap != null; use = snap != null ? snap.mod() : br.mod; learning = !leagueRound && !br.frozen && c.pLearn;
        pers = c.personality.equals("mixed") ? PERS[br.rng.nextInt(PERS.length)] : c.personality;
        mult = MULT.get(pers);
        blocksLeft = c.placeBlocks;
        bb = pers.equals("base") ? new PlayerBase(this) : null;
        v2 = c.playerV2;
        mixA = new int[acts(c).size()];
        Arrays.fill(triedAt, Long.MIN_VALUE / 2);
        Arrays.fill(wt, 1.0); Arrays.fill(ndH, 99); Arrays.fill(hpH, 1);
        if (v2) {
            if (learning) { eps = new double[TH_N]; for (int i = 0; i < (c.tools ? TH_N : TH_LEGACY); i++) eps[i] = br.rng.nextBoolean() ? c.pTuneSigma : -c.pTuneSigma; } // tool scales perturbed only with tools on (same random stream otherwise)
            for (int i = 0; i < TH_N; i++) wt[i] = Math.exp(Math.max(-2, Math.min(2, br.theta[i] + (eps == null ? 0 : eps[i]))));
        }
    }

    /** Where ESCAPE leads: the room exit, or the door of the current base. */
    Vec exit() { return bb != null ? bb.exitPoint() : a.room.exit; }

    // frozen / snapshot / restore live on the Arena-wide brain
    Snap snapshot() { return br.snapshot(); }
    void restore(Snap s) { br.restore(s); }
    void frozen(boolean f) { br.frozen = f; }

    void rew(long t, double r) { evT.add(t); evR.add(r); roundR += r; }

    /** v2: an extra credit event that is not part of the round return (damage also charged to the decision before the Echo closed in). */
    void rewX(long t, double r) { evT.add(t); evR.add(r); }

    // ---------- perception ----------
    private void sense(long t) {
        sense = p.rp == null ? p.senseNow() : p.rp.sense(t);
        for (Echo e : sense.near()) { Th h = known.computeIfAbsent(e, k -> new Th()); h.e = e; h.pos = p.rp == null ? e.pos : p.rp.posOf(e); h.seen = t; h.vis = h.lastVis = sense.vis().contains(e); if (h.vis) h.hp = e.hp01(); }
        // an Echo is only known dead when it fell in sight; an unseen one stays remembered where it was last seen
        known.entrySet().removeIf(en -> en.getKey().hp <= 0 && en.getValue().lastVis && t - en.getValue().seen <= 5 || t - en.getValue().seen > 240 || p.rp != null && p.rp.forgot(en.getKey(), t)); // realistic: unseen Echoes fade from memory
        active.clear();
        for (Th h : known.values()) { if (t - h.seen > 90) continue; if (h.seen != t) h.vis = false; active.add(h); }
        nd = 99;
        for (Th h : active) nd = Math.min(nd, Echo.flat(h.pos, p.pos));
        ndNow = 99;
        for (Th h : active) if (h.seen == t) ndNow = Math.min(ndNow, Echo.flat(h.pos, p.pos));
        dLoot = Echo.flat(p.pos, p.goal); dExit = Echo.flat(p.pos, exit());
        ndH[(int) (t & 15)] = nd; hpH[(int) (t & 127)] = hp01();
    }

    /** Test hook: treat e as known now. */
    void know(Echo e, long t) { Th h = known.computeIfAbsent(e, k -> new Th()); h.e = e; h.pos = e.pos; h.seen = t; h.vis = true; if (!active.contains(h)) active.add(h); }

    private boolean surrounded() {
        double sx = 0, sz = 0; int n = 0;
        for (Th h : active) { double d = Echo.flat(h.pos, p.pos); if (d > 12) continue; Vec u = new Vec(h.pos.x() - p.pos.x(), 0, h.pos.z() - p.pos.z()).norm(); sx += u.x(); sz += u.z(); n++; }
        return n >= 2 && Math.hypot(sx, sz) / n < .5;
    }

    double hp01() { return Math.min(1, (p.hp + p.absorb * .5) / a.c.playerHealth); }

    private int facts() {
        int s = L;
        if (dLoot < 4) s |= AL;
        if (hasLoot) s |= HL;
        if (dExit < 2.5) s |= AE;
        boolean ts = false; for (Th h : active) if (Echo.flat(h.pos, p.pos) < 24) ts = true;
        if (ts) s |= TS;
        if (nd < 9) s |= TC;
        if (surrounded()) s |= SU;
        if (hp01() < (v2 ? Math.max(.2, Math.min(.75, .45 * wt[TH_LOW_HP])) : .45)) s |= LO;
        if (p.foods > 0 || p.apples > 0) s |= HF;
        if (!ts && p.recent < .5) s |= SF;
        if (v2) {
            if (blocksLeft >= 2) s |= BL2;
            if (blocksLeft >= 3) s |= BL3;
            if (blocksLeft >= 4) s |= BL4;
            if (p.ph.ground && a.room.at(p.pos.bx(), p.pos.by() - 1, p.pos.bz()) == Room.STONE) s |= ST;
            if (shMode >= 0) s |= BL2 | BL3 | BL4 | (shMode == DIG ? ST : 0); // keeping the running shelter needs no new blocks (any shelter pick = keep it)
            if (c.tools) {
                if (p.arrows > 0) s |= AR;
                if (p.fires > 0) s |= FU;
                if (p.pearls > 0 && !p.pearlFlying) s |= PE;
                if (c.fenceOn() && blocksLeft >= 2) s |= FN;
            }
        }
        return s;
    }

    float[] macroX(long t) {
        int n10 = 0; for (Th h : active) if (Echo.flat(h.pos, p.pos) < 10) n10++;
        if (v2) { // + in strike range (fresh sightings only), how recently a shelter / a barricade ended, recent damage: what the learner needs to pick engage / run itself
            double rs = shEnd < 0 ? 0 : Math.max(0, 1 - (t - shEnd) / 60.0);
            Th nr = nearestTh();
            Vec ex = exit(), lt = p.goal;
            double[] hr = heard(t);
            boolean none = active.isEmpty();
            return flt(Math.min(nd, 40) / 20, hp01(), n10 / 3.0, dLoot / 80, dExit / 80, p.stamina / 100, hasLoot ? 1 : 0, a.room.isDark(p.pos) ? 1 : 0,
                ndNow < 4.5 ? 1 : 0, rs, shWasBarr ? rs : 0, Math.min(1, p.recent), shMode >= 0 ? 1 : 0, shMode >= 0 ? blocksLeft / (double) Math.max(1, c.placeBlocks) : 0,
                c.tools ? p.arrows / (double) Math.max(1, c.quiver) : 0, c.tools ? p.fires / (double) Math.max(1, c.fireUses) : 0, c.tools && p.pearls > 0 && !p.pearlFlying ? 1 : 0,
                c.tools ? hazardDist() : 1, c.tools ? fenceSides() : 0,
                // own shelter state, what is known of the Echoes (count, freshness, spread) and of their rocks
                shMode < 0 ? 0 : holding() ? 1 : .5, shMode < 0 ? 0 : Math.max(-1, Math.min(1, (p.pos.by() - shBase) / 4.0)), shMode < 0 ? 0 : Math.min(1, shHit),
                shFailAt < 0 ? 0 : Math.max(0, 1 - (t - shFailAt) / 1200.0), Math.min(1, active.size() / 6.0), lastSeenAge(t), spread(), rockNear(),
                rangedAt < 0 ? 0 : Math.max(0, 1 - (t - rangedAt) / 200.0),
                // what a human reads off the scene: who sees me, how fast they close, calls heard, my hp trend, the clock, room to move, where they stand relative to the exit / the loot
                sense == null ? 0 : Math.min(1, sense.vis().size() / 4.0), closing(t), hr[0], hr[1], hr[2], Math.max(-1, Math.min(1, hp01() - hpH[(int) ((t + 1) & 127)])),
                Math.max(0, Math.min(1, 1 - (t - Math.max(0, t0)) / (double) c.roundTicks)), openDirs(), cosTo(nr, ex), cosTo(nr, lt), blocked(lt), blocked(ex),
                nr == null ? 1 : nr.hp, hasLoot && tLoot >= 0 ? Math.min(1, (t - tLoot) / 1200.0) : 0, hiddenShare(), !none && ndNow >= 99 ? 1 : 0, none ? 1 : 0,
                0, 0, 0, 0, 0); // per-action slots (xa)
        }
        return flt(Math.min(nd, 40) / 20, hp01(), n10 / 3.0, dLoot / 80, dExit / 80, p.stamina / 100, hasLoot ? 1 : 0, a.room.isDark(p.pos) ? 1 : 0);
    }


    // ---------- scene features ----------
    static double segDist(Vec q, Vec a, Vec b) {
        double ax = b.x() - a.x(), az = b.z() - a.z(), l2 = ax * ax + az * az, u = l2 < 1e-9 ? 0 : Math.max(0, Math.min(1, ((q.x() - a.x()) * ax + (q.z() - a.z()) * az) / l2));
        return Math.hypot(q.x() - a.x() - u * ax, q.z() - a.z() - u * az);
    }

    /** Distance of the nearest known Echo to the straight way from me to `to`, scaled to 0..1 (1 = none within 12). */
    private double blocked(Vec to) { double b = 12; if (to != null) for (Th h : active) b = Math.min(b, segDist(h.pos, p.pos, to)); return b / 12; }

    /** Cosine between my bearing to the Echo and to `to` (0 = no Echo known): +1 = the Echo stands towards it. */
    private double cosTo(Th h, Vec to) {
        if (h == null || to == null) return 0;
        double ex = h.pos.x() - p.pos.x(), ez = h.pos.z() - p.pos.z(), tx = to.x() - p.pos.x(), tz = to.z() - p.pos.z(), n = Math.hypot(ex, ez) * Math.hypot(tx, tz);
        return n < 1e-6 ? 0 : (ex * tx + ez * tz) / n;
    }

    /** Closing speed of the nearest known Echo over the last 15 ticks, blocks/s / 8, -1..1 (+ = closing in). */
    private double closing(long t) {
        double o = ndH[(int) ((t + 1) & 15)];
        return o >= 99 || nd >= 99 ? 0 : Math.max(-1, Math.min(1, (o - nd) / 15 * 20 / 8));
    }

    /** Echo calls the Arena already broadcast, heard within earshot (EchoBehaviour.HEARING) in the last 300 ticks: count / 4, youngest age / 300, nearest distance / HEARING. */
    private double[] heard(long t) {
        int n = 0; double age = 300, dist = lastnative.echo.EchoBehaviour.HEARING;
        for (double[] k : a.calls) {
            double ag = t - k[0], d = Math.hypot(k[1] - p.pos.x(), k[2] - p.pos.z());
            if (ag < 0 || ag > 300 || d > lastnative.echo.EchoBehaviour.HEARING) continue;
            n++; age = Math.min(age, ag); dist = Math.min(dist, d);
        }
        return new double[] {Math.min(1, n / 4.0), age / 300, dist / lastnative.echo.EchoBehaviour.HEARING};
    }

    /** Share of the 8 directions with a standable, climbable cell 3 blocks away. */
    private double openDirs() {
        int n = 0;
        for (int k = 0; k < 8; k++) {
            double x = p.pos.x() + Math.cos(k * Math.PI / 4) * 3, z = p.pos.z() + Math.sin(k * Math.PI / 4) * 3;
            if (x < a.room.x0 + 1 || z < a.room.z0 + 1 || x > a.room.x0 + a.room.w - 1 || z > a.room.z0 + a.room.d - 1) continue;
            Vec v = new Vec(x, a.room.gy(new Vec(x, 0, z)), z);
            if (a.room.free(v) && !a.room.liquid(v.bx(), v.by(), v.bz()) && Math.abs(v.y() - p.pos.y()) <= 1.5) n++;
        }
        return n / 8.0;
    }

    /** Share of the (cell, known Echo) pairs among 8 cells 5 blocks round me that the Echo could not see. */
    private double hiddenShare() {
        if (active.isEmpty()) return 0;
        int hid = 0, tot = 0;
        for (int k = 0; k < 8; k++) {
            double x = p.pos.x() + Math.cos(k * Math.PI / 4) * 5, z = p.pos.z() + Math.sin(k * Math.PI / 4) * 5;
            Vec v = new Vec(x, a.room.gy(new Vec(x, 0, z)), z);
            if (!a.room.free(v)) continue;
            for (Th h : active) { tot++; if (!a.room.visualClear(h.pos.add(0, 1.6, 0), v.add(0, 1.6, 0))) hid++; }
        }
        return tot == 0 ? 0 : hid / (double) tot;
    }

    // ---------- per-action features: the same state seen through each macro's own destination ----------
    private float[] xBase;
    private final float[][] xAct = new float[ACTS2.size()][];
    private final Vec[] cellAt = new Vec[ACTS2.size()];
    private final boolean[] cellDone = new boolean[ACTS2.size()];

    private void prepX(long t) { xBase = macroX(t); Arrays.fill(xAct, null); Arrays.fill(cellDone, false); }

    /** Where macro i leads (the subject for fighting macros, my own cell for the ones that stay put). */
    private Vec dest(int i) {
        Vec d = switch (i) {
            case GO_LOOT, GRAB -> p.goal;
            case GO_EXIT -> exit();
            case COVER, BREAK, RUN -> { if (!cellDone[i]) { cellAt[i] = pickCell(i, false); cellDone[i] = true; } yield cellAt[i]; }
            case ENGAGE, KITE, SHOOT2, FIRE2, BARR2, FENCE2, DOOR2 -> { Th h = nearestTh(); yield h == null ? null : h.pos; }
            case PEARL2 -> hasLoot ? exit() : p.goal;
            default -> null;
        };
        return d == null ? p.pos : d;
    }

    /** The decision vector of macro i: the shared state plus its destination's distance, exposure, hiddenness, race (who gets there first) and blockage. */
    float[] xa(int i) {
        if (!v2) return xBase;
        float[] x = xAct[i];
        if (x != null) return x;
        x = xBase.clone();
        Vec d = dest(i);
        double dist = Echo.flat(p.pos, d), hid = 1, race = 1;
        if (!active.isEmpty()) {
            int n = 0; double em = 1e9;
            for (Th h : active) { if (!a.room.visualClear(h.pos.add(0, 1.6, 0), d.add(0, 1.6, 0))) n++; em = Math.min(em, Echo.flat(h.pos, d)); }
            hid = n / (double) active.size(); race = Math.max(-1, Math.min(1, (em - dist) / 20));
        }
        int k = MF2 - 5;
        x[k] = (float) Math.min(1, dist / 40); x[k + 1] = (float) Math.min(1, danger(p.pos, d, true) / 3); x[k + 2] = (float) hid; x[k + 3] = (float) race; x[k + 4] = (float) blocked(d);
        return xAct[i] = x;
    }

    /** Ticks since the freshest sighting of a known Echo, scaled to 0..1 (1 = none known or 90+ ticks old). */
    private double lastSeenAge(long t) { double b = 1; for (Th h : active) b = Math.min(b, (t - h.seen) / 90.0); return Math.max(0, b); }

    /** Bearing spread of the known Echoes within 24: 0 = all on one side (or fewer than two), 1 = all around. */
    private double spread() {
        double sx = 0, sz = 0; int n = 0;
        for (Th h : active) { double d = Echo.flat(h.pos, p.pos); if (d > 24 || d < 1e-6) continue; sx += (h.pos.x() - p.pos.x()) / d; sz += (h.pos.z() - p.pos.z()) / d; n++; }
        return n < 2 ? 0 : 1 - Math.hypot(sx, sz) / n;
    }

    /** Distance to the nearest rock in flight within 24, scaled to 0..1 (1 = none). */
    private double rockNear() {
        double b = 24;
        for (Arena.Rock r : a.rocks) b = Math.min(b, Math.sqrt((r.x - p.pos.x()) * (r.x - p.pos.x()) + (r.y - p.pos.y() - 1) * (r.y - p.pos.y() - 1) + (r.z - p.pos.z()) * (r.z - p.pos.z())));
        return b / 24;
    }

    // ---------- planning ----------
    private double[] costs(int f, float[] x, double[] fac) {
        double foes = 0; for (Th h : active) if (Echo.flat(h.pos, p.pos) < 14) foes += h.hp;
        double[] c0 = baseCosts(dLoot, dExit, foes, has(f, LO), blocksLeft, danger(p.pos, p.goal, false), danger(p.pos, exit(), false), a.c.lootTicks / 20.0);
        if (v2) { // shelter = three planner actions: priors in seconds, the closer the Echo the longer building takes (it arrives meanwhile)
            c0 = Arrays.copyOf(c0, ACTS2.size());
            c0[SHELTER] = 7 + .5 * Math.max(0, 12 - nd); c0[PIL2] = 7 + Math.max(0, 9 - nd); c0[BARR2] = 6;
            c0[SHOOT2] = 3 + (p.arrows < 4 ? 2 : 0); c0[FIRE2] = 4; c0[PEARL2] = 5; c0[FENCE2] = 5; c0[DOOR2] = 5.5; c0[SNEAK2] = 3; // priors in seconds; the learner scales them
        }
        for (int i = 0; i < c0.length; i++) {
            double m = i >= 12 ? 1 : mult[i < mult.length ? i : SHELTER];
            if (v2) m *= wt[thCost(i)];
            if (fac != null) m *= 2 - fac[i];
            if (learning) m = Math.max(.3, m - Math.min(.45, .35 * Math.sqrt(Math.log(2 + br.mdec) / (1 + br.mn[i]))));
            c0[i] *= m;
        }
        return c0;
    }

    /** The macro learner's factor per planner action, asked once per replan (costs and ranking share it); null without a learner. */
    private double[] factors(float[] x) {
        if (use.macro == null) return null;
        List<String> n = acts(c);
        double[] r = new double[n.size()];
        for (int i = 0; i < r.length; i++) r[i] = use.macro.factor(n.get(i), dbl(xa(i)));
        return r;
    }

    /** The ranking of later planning steps: the factors, null while the model is untrusted (none, or every factor is exactly 1). */
    static double[] rank(double[] fac) {
        if (fac == null) return null;
        for (double v : fac) if (v != 1) return fac;
        return null;
    }

    private void replan(long t, int f) {
        long a0 = System.nanoTime();
        prepX(t);
        float[] x = xBase;
        double[] fac = factors(x), cs = costs(f, x, fac), rk = v2 ? rank(fac) : null;
        PS[PS_ADV].addAndGet(System.nanoTime() - a0);
        double[] pr = prio(pers, f, c.escape, v2 ? wt : null);
        double urg = c.pUrgency ? 1 + (v2 ? Math.min(3 * wt[TH_URG_CAP], (t - t0) / (900.0 * wt[TH_URG_RATE])) : Math.min(3, (t - t0) / 900.0)) : 1; // stalemate breaker: the longer the round, the more the loot and exit outweigh hiding
        pr[0] *= urg; pr[1] *= urg; pr[2] /= Math.sqrt(urg);
        cs[SHELTER] *= urg; cs[BREAK] *= Math.sqrt(urg); cs[KITE] *= Math.sqrt(urg);
        var plan = v2 ? planDeep(f, pr, cs, c.pMaxSteps, beams(c.pBeam), c.pNodes, c.pPlanMs, rk) : plan(f, pr, cs);
        int pick = plan == null || plan.steps().isEmpty() ? (!hasLoot ? (has(f, AL) ? GRAB : GO_LOOT) : c.escape ? GO_EXIT : GRAB) : acts(c).indexOf(plan.steps().get(0).name());
        boolean explored = false; int nOk = 1;
        if (v2 && learning && t < exploreUntil && exploreAct >= 0 && actions2(cs).get(exploreAct).pre().test(f)) pick = exploreAct; // an explored macro is carried for EXPLORE_HOLD ticks so it can show what it does
        else if (learning && br.rng.nextDouble() < br.eps()) {
            var acts = v2 ? actions2(cs) : actions(cs); List<Integer> ok = new ArrayList<>();
            for (int i = 0; i < acts.size(); i++) if (acts.get(i).pre().test(f) && !(!v2 && i == SHELTER && blocksLeft < 2)) ok.add(i);
            if (!ok.isEmpty()) { pick = ok.get(br.rng.nextInt(ok.size())); explored = true; nOk = ok.size(); if (v2) { exploreAct = pick; exploreUntil = t + EXPLORE_HOLD; } }
        }
        if (!v2 && c.pHitBack && nd < 4.5 && !(has(f, LO) && has(f, SU)) && !(shMode >= 0)) pick = ENGAGE; // hunters outrun a runner: in strike range, hit back
        if (!v2 && t < forceUntil && forced >= 0 && has(f, TS) && nd >= 4.5) pick = forced;
        if (p.rp != null && !explored && p.rp.slip()) { // realistic: a human slip, a random applicable macro
            var acts = v2 ? actions2(cs) : actions(cs); List<Integer> ok = new ArrayList<>();
            for (int i = 0; i < acts.size(); i++) if (acts.get(i).pre().test(f) && !(!v2 && i == SHELTER && blocksLeft < 2)) ok.add(i);
            if (!ok.isEmpty()) pick = ok.get(p.rp.rng.nextInt(ok.size()));
        }
        if (pick != cur) { if (v2 && learning) { if (cur >= 0) switched(t, cur); pathLog.add(new long[] {t, pick}); } cur = pick; eatT = 0; evadeTo = null; routeTo = null; p.way.clear(); p.bowT = 0; }
        mixA[pick]++; p.mix[BUCKET[pick]]++;
        if (learning) { mDec.add(new Dec(t, pick, xa(pick))); br.mn[pick]++; br.mdec++; }
        if (v2 && learning && begin(t, pick, xa(pick), explored ? br.eps() / nOk : 1 - br.eps() + br.eps() / Math.max(1, nOk), explored)) alt(t, pick, f);
        nextPlan = t + (has(f, TS) ? 10 : 20) + (p.rp == null ? 0 : p.rp.planJitter());
    }

    // ---------- per-macro attempts ----------
    static boolean shelterKind(int a) { return a == SHELTER || a == PIL2 || a == BARR2 || a == FENCE2 || a == DOOR2; }

    /** Opens an attempt for the macro just picked, unless one of that kind opened within TRIAL_GAP ticks. */
    private boolean begin(long t, int a, float[] x, double prop, boolean explore) {
        if (t - triedAt[a] < TRIAL_GAP) return false;
        triedAt[a] = t;
        double d0 = a == GO_LOOT || a == GRAB ? dLoot : a == GO_EXIT ? dExit : nd;
        Att o = new Att(a, x, t, prop, explore, d0, p.foods + p.apples);
        o.nd0 = nd;
        open.add(o);
        return true;
    }

    /** The macro changed: an attempt of the old one is scored now when it ran SWITCH_MIN ticks, else dropped (too short to say anything). */
    private void switched(long t, int old) {
        if (shelterKind(old)) return;
        for (Att o : List.copyOf(open)) if (o.a == old) { if (t - o.t0 >= SWITCH_MIN) close(o, t, false); else open.remove(o); }
    }

    /** The macros the planner did not pick at a logged decision (own state vector each), for the offline trainer only: echo-player-alt.csv, never read by the online learner. */
    private void alt(long t, int pick, int f) {
        if (br.palt == null) return;
        var acts = actions2(new double[ACTS2.size()]);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < acts.size(); i++) {
            if (i == pick || !acts.get(i).pre().test(f)) continue;
            var j = lastnative.agent.AgentBrain.row(1, ACTS2.get(i), xa(i), false);
            j.addProperty("result", "ALT"); j.addProperty("run", c.variant + "-" + c.seed); j.addProperty("round", br.rounds); j.addProperty("t", t - Math.max(0, t0)); j.addProperty("chosen", ACTS2.get(pick));
            sb.append(j).append('\n');
            br.altRows++;
        }
        br.writeAlt(sb);
    }

    /** Books this tick into every open attempt (health lost, damage dealt, healing, kills, its own success test) and scores those past their TRIAL. */
    private void attempts(long t, double dw, double tw, double hw, double kw) {
        double mh = c.playerHealth;
        for (Att o : List.copyOf(open)) {
            o.loss += tw / mh; o.dealt += dw; o.healed += hw; o.kills += kw;
            o.got |= switch (o.a) {
                case GO_LOOT -> dLoot < 4 || o.d0 - dLoot >= Math.min(15, o.d0 / 2); // arrived, or closed half the way (at most 15 blocks) in the window
                case GRAB -> hasLoot;
                case GO_EXIT -> p.escaped || hasLoot && dExit < 2.5 || o.d0 - dExit >= Math.min(15, o.d0 / 2);
                case COVER, BREAK -> o.nd0 < 14 && t - o.t0 >= 40 && sense.vis().isEmpty(); // a threat was known and is now out of sight
                case ENGAGE, KITE, SHOOT2, FIRE2 -> o.dealt > 0 || o.kills > 0;
                case EAT -> o.healed > 0 || p.foods + p.apples < o.food0;
                case RUN, PEARL2 -> o.nd0 < 14 && (active.isEmpty() || nd >= o.d0 + 6);
                case SNEAK2 -> o.nd0 < 14 && t - o.t0 >= 40 && nd >= o.d0 + 2; // the threat drifted away while I stood silent
                default -> false; // shelters: scored at the end (no damage taken in the window)
            };
            if (t - o.t0 >= TRIAL) close(o, t, false);
        }
    }

    /** Scores an attempt: fail = the shelter broke or stalled (no success whatever it got). The live correction learns the label at once. */
    private void close(Att o, long t, boolean fail) {
        if (!open.remove(o)) return;
        boolean worked = !fail && (shelterKind(o.a) ? o.loss < .01 && o.nd0 < 15 : o.got); // a shelter only counts when a hunter was close at the start
        o.value = (worked ? 1 : NOMISS) - LOSS_W * Math.min(1, o.loss);
        o.ok = o.value >= GOOD; o.t1 = t;
        closed.add(o);
        br.learnAttempt(ACTS2.get(o.a), o.x, o.ok);
    }

    // ---------- tick ----------
    private long t0 = -1;

    Echo tick(long t) {
        if (t0 < 0) t0 = t;
        tick = t; p.recent *= .975; p.blocking = false;
        double dw = p.dealtW, tw = p.takenW, kw = p.killsW, hw = p.healW;
        double bw = p.blockedW; p.blockedW = 0;
        dealtSum += dw; takenSum += tw;
        if (v2) {
            if (dw + tw + kw + hw + bw > 0) {
                double hit = (.06 + (hasLoot ? c.lootHitCost : 0)) * tw; // damage taken with the loot costs extra
                rew(t - 1, .04 * dw + kw - hit + .02 * hw + c.blockReward * bw);
                if (tw > 0 && closeSince >= 0) rewX(closeSince - 1, -c.creditEngage * hit); // also charge the decision before the Echo closed in
            }
        } else if (dw + tw + kw + hw + bw > 0) rew(t - 1, .04 * dw + kw - .06 * tw + .02 * hw + c.blockReward * bw); // blockReward: learned worth of damage a shield soaked
        p.dealtW = p.takenW = p.healW = 0; p.killsW = 0;
        sense(t);
        if (v2) { if (nd < 9) { if (closeSince < 0) closeSince = t; } else if (nd > 14) closeSince = -1; }
        boolean sh0 = shMode >= 0;
        Echo hit = null;
        boolean unfinished = shMode == BARR || shMode == FEN || shMode == DOR || shMode == DIG && shPhase < 2 || shMode == PILLAR && shPhase == 0;
        if (v2) {
            if (tw > 0 && nd > 4.5) rangedAt = t;
            if (learning) attempts(t, dw, tw, hw, kw);
            if (shMode >= 0) shelterWatch(t, tw, unfinished);
        } else if (shMode >= 0 && nd < 3.5 && unfinished) { shMode = -1; cur = -1; nextPlan = t; } // unfinished shelter: fight instead
        if (bb != null && bb.control(t)) hit = bb.hit;
        else if (shMode >= 0) hit = shelterTick(t);
        else {
            int f = facts();
            if (p.rp == null ? t >= nextPlan || f != st || cur < 0 : p.rp.decide(t, nextPlan, f != st, cur < 0)) replan(t, f);
            st = f;
            hit = exec(t);
        }
        if (v2 && sh0 && shMode < 0) { shEnd = t; shWasBarr = lastSh == BARR; }
        if (burnAt <= t) burn(t);
        p.goalDist = dLoot;
        if (!hasLoot) {
            lootTime = dLoot < 4 ? lootTime + 1 : 0;
            if (lootTime >= c.lootTicks) { hasLoot = true; tLoot = t; rew(t, 10); if (!c.escape) p.lootT = (int) c.lootTicks; }
        }
        p.stamina = p.sprint ? p.stamina - (p.jumping ? 1.6 : 1) : Math.min(100, p.stamina + .6);
        if (p.stamina <= 0) p.exhausted = true; else if (p.exhausted && p.stamina >= 25) p.exhausted = false;
        p.blockT = p.blocking ? p.blockT + 1 : 0;
        return hit;
    }

    /** v2: a shelter in a hold phase (pillar top, sealed shaft). */
    boolean holding() { return shMode == PILLAR && shPhase == 1 || shMode == DIG && shPhase == 2; }

    /**
     * v2 shelter watch. A broken shelter (knocked off the pillar top, the seal over the shaft gone) or one that stopped making progress (a roof over the
     * pillar, water, a block it cannot place) ends at once as a failed attempt; control goes back to the planner. Otherwise the learned macro values re-decide
     * keep (any shelter action) vs anything else when an Echo is inside the trigger distance while building, when the player is hurt, and whenever the hold
     * timer is up. Leaving a hold unhurt (or any shaft) dismantles it the normal way; leaving it hurt drops it.
     */
    private void shelterWatch(long t, double tw, boolean unfinished) {
        shHit += tw / c.playerHealth;
        int y = p.pos.by();
        if (y != shProgY || shPhase != shProgPhase || placed != shProgPlaced || shN != shProgN) { shProgY = y; shProgPhase = shPhase; shProgPlaced = placed; shProgN = shN; shProgAt = t; }
        boolean hold = holding();
        boolean broken = shMode == PILLAR && shPhase == 1 && y < shBase + 2 || shMode == DIG && shPhase == 2 && a.room.at(p.pos.bx(), y + 2, p.pos.bz()) != Room.STONE;
        if (broken || !hold && t - shProgAt > STALL) { failShelter(t); return; }
        if (t < shDecideAt || !(unfinished && nd < 3.5 * wt[TH_ABORT] || tw > 0 || hold && t >= holdUntil)) return;
        shDecideAt = t + 20;
        replan(t, facts());
        if (shelterKind(cur)) return;
        if (shMode == DIG && shPhase == 2) { shPhase = 3; digAt = t; shN = 0; }
        else if (shMode == PILLAR && shPhase == 1 && tw <= 0) { shPhase = 2; digAt = t; }
        else { shMode = -1; shEnd = t; shWasBarr = lastSh == BARR; }
    }

    /** The shelter broke or stalled: its open attempts fail, the planner takes over this tick. */
    private void failShelter(long t) {
        for (Att o : List.copyOf(open)) if (shelterKind(o.a)) close(o, t, true);
        shFailAt = t; shMode = -1; shEnd = t; shWasBarr = lastSh == BARR; cur = -1; nextPlan = t;
    }

    private boolean sprintOk() { return !p.exhausted && p.stamina > (v2 ? 20 * wt[TH_STAM] : 20) && p.food > 6; }

    private Echo exec(long t) {
        switch (cur) {
            case GO_LOOT -> walk(p.goal, false, t);
            case GRAB -> { if (dLoot > 3.5) walk(p.goal, false, t); else if (active.isEmpty()) p.yaw += 3; }
            case GO_EXIT -> {
                walk(exit(), false, t);
                if (hasLoot && dExit < 2) { if (bb != null) bb.arrive(); else { p.escaped = true; p.lootT = (int) c.lootTicks; rew(t, 15); } }
            }
            case COVER, BREAK, RUN -> { return evade(t); }
            case ENGAGE, KITE -> { return fight(t, cur == KITE); }
            case EAT -> eat(t);
            case SHELTER, PIL2, BARR2, FENCE2, DOOR2 -> { if (!startShelter(t)) return evade(t); return shelterTick(t); }
            case SHOOT2 -> { return shoot(t); }
            case FIRE2 -> { return lightFire(t); }
            case PEARL2 -> { return pearl(t); }
            case SNEAK2 -> { return sneakStill(t); }
            default -> { }
        }
        return null;
    }

    // ---------- walking: danger-aware routes, bridging ----------
    /** Danger of the straight line a-b: Echoes near it, more when they could see the spot (los). */
    double danger(Vec x, Vec y, boolean los) {
        if (!c.pDanger || active.isEmpty()) return 0;
        double len = Echo.flat(x, y), sum = 0;
        int n = Math.max(1, (int) Math.min(16, len / 3));
        for (int i = 1; i <= n; i++) {
            Vec s = new Vec(x.x() + (y.x() - x.x()) * i / n, x.y(), x.z() + (y.z() - x.z()) * i / n);
            for (Th h : active) {
                double d = Echo.flat(h.pos, s);
                if (d >= 16) continue;
                double w = (1 - d / 16) * (1 - d / 16);
                if (los && !a.room.visualClear(h.pos.add(0, 1.6, 0), s.add(0, 1.6, 0))) w *= .25;
                sum += w * .8;
            }
        }
        return sum;
    }

    private double polyDanger(Vec from, List<Vec> way) {
        double d = 0, len = 0; Vec cur = from;
        for (Vec w : way) { d += danger(cur, w, true); len += cur.dist(w); cur = w; }
        return d;
    }

    private double polyLen(Vec from, List<Vec> way) { double len = 0; Vec cur = from; for (Vec w : way) { len += cur.dist(w); cur = w; } return len; }

    /** Cheapest of the direct path and four detours (via points left/right of the middle) by length + 6 x exposure to the known Echoes. */
    List<Vec> route(Vec to) {
        List<Vec> base = a.room.pathThrough(p.pos, to);
        if (base.isEmpty() || !c.pDanger || active.isEmpty()) return base;
        double d0 = polyDanger(p.pos, base);
        if (d0 < .3) return base;
        double best = polyLen(p.pos, base) + 6 * d0; List<Vec> bw = base;
        Vec mid = new Vec((p.pos.x() + to.x()) / 2, 0, (p.pos.z() + to.z()) / 2), dir = new Vec(to.x() - p.pos.x(), 0, to.z() - p.pos.z()).norm(), perp = new Vec(-dir.z(), 0, dir.x());
        for (double off : new double[] {-12, 12, -24, 24}) {
            Vec via = a.room.clampIn(mid.add(perp.x() * off, 0, perp.z() * off));
            List<Vec> w1 = a.room.pathThrough(p.pos, via), w2 = a.room.pathThrough(via, to);
            if (w1.isEmpty() || w2.isEmpty()) continue;
            List<Vec> w = new ArrayList<>(w1); w.addAll(w2);
            double cost = polyLen(p.pos, w) + 6 * polyDanger(p.pos, w);
            if (cost < best) { best = cost; bw = w; }
        }
        return bw;
    }

    private boolean threatened() { return !active.isEmpty() && nd < 25; }

    /** Walk to `to` along the (re)planned route; no route (gap, water) = bridge with blocks. */
    void walk(Vec to, boolean flee, long t) {
        // body stuck against what the grid route calls open (a corner, a leaf ceiling over a step): step aside with a jump, then re-route
        // from the new cell; no route at all (a shaft, a pit) = climb out on blocks. Without this a player pushed one wall for a whole round.
        if (p.ph.stuck) {
            p.ph.still = 0; p.ph.stuck = false;
            if (p.way.isEmpty() && blocksLeft > 0) { climbY = p.pos.by() + 2; climbFrom = p.pos.by(); climbAt = t; }
            else { sideUntil = t + 12; side = br.rng.nextBoolean() ? 1 : -1; }
            p.way.clear(); routeTo = null;
        }
        if (climbY > p.pos.by() && blocksLeft > 0) {
            if (p.pos.by() > climbFrom) { climbFrom = p.pos.by(); climbAt = t; }
            if (t - climbAt <= STALL) { pillarStep(t, climbY); return; }
            // the climb rose nothing for STALL ticks (a roof, water): step aside instead and let the planner decide again
            sideUntil = t + 12; side = br.rng.nextBoolean() ? 1 : -1; p.way.clear(); routeTo = null; nextPlan = t;
        }
        climbY = Integer.MIN_VALUE;
        if (t < sideUntil) { Vec d = new Vec(to.x() - p.pos.x(), 0, to.z() - p.pos.z()).norm(); p.move(new Vec(-d.z() * side, 0, d.x() * side), c.playerWalk); p.jumpReq = p.ph.ground; return; }
        if (p.way.isEmpty() || routeTo == null || routeTo.dist(to) > 3 || t >= repathAt) { p.way.clear(); routeTo = to; repathAt = t + (threatened() ? 25 : 80); p.way.addAll(route(to)); }
        boolean sp = sprintOk() && (flee || dist(to) > (v2 ? 8 * wt[TH_SPRINT_D] : 8));
        if (p.way.isEmpty()) { if (c.pBridge && blocksLeft > 0) bridge(to, t); else { Vec d = new Vec(to.x() - p.pos.x(), 0, to.z() - p.pos.z()).norm(); p.turn(d); p.move(d, c.playerWalk); } return; }
        Vec w = p.way.peek(), d = new Vec(w.x() - p.pos.x(), 0, w.z() - p.pos.z()).norm();
        if (flee && c.pBridge && blocksLeft > 2 && gapAhead(d)) { bridge(w, t); return; }
        p.sprint = sp; p.jumping = sp && flee && t % (v2 ? Math.max(4, Math.round(12 * wt[TH_JUMP])) : 12) == 0; p.jumpReq = p.jumping;
        p.follow(sp ? c.playerSprint : c.playerWalk);
    }

    double dist(Vec to) { return Echo.flat(p.pos, to); }

    private boolean gapAhead(Vec d) {
        int ax = (int) Math.floor(p.pos.x() + d.x() * 1.3), az = (int) Math.floor(p.pos.z() + d.z() * 1.3), fy = p.pos.by();
        Room r = a.room;
        return !r.solid(ax, fy, az) && (r.liquid(ax, fy - 1, az) || !r.solid(ax, fy - 1, az) && !r.solid(ax, fy - 2, az) && !r.solid(ax, fy - 3, az));
    }

    /** Sneak-bridge towards `to`: place the missing floor block one step ahead (water and gaps), walk once it is there. */
    void bridge(Vec to, long t) {
        Vec d = new Vec(to.x() - p.pos.x(), 0, to.z() - p.pos.z()).norm();
        p.turn(d);
        int ax = (int) Math.floor(p.pos.x() + d.x() * 1.2), az = (int) Math.floor(p.pos.z() + d.z() * 1.2), fy = p.pos.by();
        if (ax == p.pos.bx() && az == p.pos.bz()) { ax = (int) Math.floor(p.pos.x() + d.x() * 1.7); az = (int) Math.floor(p.pos.z() + d.z() * 1.7); }
        if (gapAhead(d) || a.room.liquid(ax, fy - 1, az)) {
            if (blocksLeft > 0 && t >= placeAt && place(ax, fy - 1, az, false, t)) bridged.add(new int[] {ax, fy - 1, az});
            else p.move(d, .3);
        } else p.move(d, c.playerSneak * 1.3);
        burnAt = Math.min(burnAt, t + 6);
    }

    /** Burn the bridge behind: an old bridge block more than 3 blocks back is removed (within reach) while Echoes are about. */
    private void burn(long t) {
        burnAt = t + 6;
        while (bridged.size() > 3 && !active.isEmpty()) {
            int[] b = bridged.peekFirst();
            if (p.pos.add(0, 1.6, 0).dist(new Vec(b[0] + .5, b[1] + .5, b[2] + .5)) > 4.5) { bridged.pollFirst(); continue; }
            bridged.pollFirst(); breakAt(b[0], b[1], b[2], true); return;
        }
    }

    // ---------- blocks ----------
    boolean placeOk(int x, int y, int z, boolean seal) {
        Room r = a.room; byte b = r.at(x, y, z);
        if (b != Room.AIR && b != Room.WATER) return false;
        int bx = p.pos.bx(), bz = p.pos.bz(), by = p.pos.by();
        if (x == bx && z == bz && (y == by || y == by + 1)) return false;
        if (p.pos.add(0, 1.6, 0).dist(new Vec(x + .5, y + .5, z + .5)) > 4.5) return false;
        for (Echo e : a.echoes) if (e.hp > 0 && Math.abs(e.pos.x() - x - .5) < .9 && Math.abs(e.pos.z() - z - .5) < .9 && e.pos.y() < y + 1 && e.pos.y() + 1.8 > y) return false;
        if (seal) return true;
        return r.solid(x + 1, y, z) || r.solid(x - 1, y, z) || r.solid(x, y + 1, z) || r.solid(x, y - 1, z) || r.solid(x, y, z + 1) || r.solid(x, y, z - 1);
    }

    /** Places a stone block (a seal is allowed over the player's own hole; placing is limited to placeBlocks per round). */
    boolean place(int x, int y, int z, boolean seal, long t) {
        if (blocksLeft <= 0 || !placeOk(x, y, z, seal)) return false;
        changes.add(new int[] {x, y, z, a.room.at(x, y, z)});
        a.room.set(x, y, z, Room.STONE); blocksLeft--; placed++; placeAt = t + 4;
        return true;
    }

    /** Places a tool block (fence) like a stone block: reach, support and Echo-overlap checks, one block of the budget, undone at round end. */
    boolean placeAs(int x, int y, int z, byte type, long t) {
        if (blocksLeft <= 0 || !placeOk(x, y, z, false)) return false;
        changes.add(new int[] {x, y, z, a.room.at(x, y, z)});
        a.room.set(x, y, z, type); blocksLeft--; placed++; placeAt = t + 4;
        if (type == Room.FENCE) a.m.fencesPlaced++;
        return true;
    }

    /** A two-cell door at (x, y..y+1, z): one block of the budget, registered so it opens for the raider. */
    boolean placeDoor(int x, int y, int z, long t) {
        if (blocksLeft <= 0 || !placeOk(x, y, z, false) || !placeOk(x, y + 1, z, true)) return false;
        for (int k = 0; k < 2; k++) { changes.add(new int[] {x, y + k, z, a.room.at(x, y + k, z)}); a.room.set(x, y + k, z, Room.DOOR); a.room.doors.add(new int[] {x, y + k, z}); }
        blocksLeft--; placed++; placeAt = t + 4; a.m.doorsPlaced++;
        return true;
    }

    /** Breaks a stone block in reach; the block goes back into the inventory. Restores the original terrain at round end. */
    boolean breakAt(int x, int y, int z, boolean instant) {
        if (a.room.at(x, y, z) != Room.STONE) return false;
        int orig = Room.AIR;
        for (int[] ch : changes) if (ch[0] == x && ch[1] == y && ch[2] == z) { orig = ch[3]; break; }
        changes.add(new int[] {x, y, z, Room.STONE});
        a.room.set(x, y, z, (byte) (orig == Room.WATER ? Room.WATER : Room.AIR)); blocksLeft++;
        return true;
    }

    /** A block an Echo changed (break, climb): restored with the player's own changes, in one reverse order, at round end. */
    void record(int x, int y, int z) { changes.add(new int[] {x, y, z, a.room.at(x, y, z)}); }
    private void restoreBlocks() { for (int i = changes.size() - 1; i >= 0; i--) { int[] ch = changes.get(i); a.room.set(ch[0], ch[1], ch[2], (byte) ch[3]); } changes.clear(); }

    // ---------- run away / cover cells ----------
    /** Best reachable cell: far from ALL known Echoes, out of their sight, short way, not through them. mode COVER nearest hidden | BREAK hidden first | RUN far first. */
    Vec pickCell(int mode) { return pickCell(mode, true); }

    /** verify = check the way to the best candidates with A* (acting); false = best scored cell only (the per-action features). */
    Vec pickCell(int mode, boolean verify) {
        if (active.isEmpty()) return null;
        Vec obj = hasLoot ? exit() : p.goal;
        double ox = obj == null ? 0 : obj.x() - p.pos.x(), oz = obj == null ? 0 : obj.z() - p.pos.z(), on = Math.hypot(ox, oz);
        double[] rs = mode == COVER ? new double[] {5, 9, 14} : new double[] {9, 15, 24};
        List<Object[]> cand = new ArrayList<>();
        for (int k = 0; k < 16; k++) for (double r : rs) {
            double ang = k * Math.PI / 8 + (flipped ? .2 : 0);
            double x = p.pos.x() + Math.cos(ang) * r, z = p.pos.z() + Math.sin(ang) * r;
            if (x < a.room.x0 + 2 || z < a.room.z0 + 2 || x > a.room.x0 + a.room.w - 2 || z > a.room.z0 + a.room.d - 2) continue;
            Vec v = new Vec(x, a.room.gy(new Vec(x, 0, z)), z);
            if (!a.room.free(v) || a.room.liquid(v.bx(), v.by(), v.bz())) continue;
            double dmin = 1e9, sum = 0, hid = 0;
            for (Th h : active) { double d = Echo.flat(h.pos, v); dmin = Math.min(dmin, d); sum += d; if (!a.room.visualClear(h.pos.add(0, 1.6, 0), v.add(0, 1.6, 0))) hid++; }
            hid /= active.size();
            double score = dmin + .25 * sum / active.size() + (mode == RUN ? 8 : 12) * hid - (mode == COVER ? .9 : mode == BREAK ? .3 : .12) * r - 2 * danger(p.pos, v, true)
                + (v2 && on > 1e-6 ? 3 * wt[TH_EXITW] * ((x - p.pos.x()) * ox + (z - p.pos.z()) * oz) / (Math.max(1e-6, Math.hypot(x - p.pos.x(), z - p.pos.z())) * on) : 0); // fleeing towards the exit / loot is worth a learned weight
            cand.add(new Object[] {score, v, r});
        }
        cand.sort(Comparator.comparingDouble(o -> -(double) o[0]));
        if (!verify) return cand.isEmpty() ? null : (Vec) cand.get(0)[1];
        for (int i = 0; i < Math.min(3, cand.size()); i++) {
            Vec v = (Vec) cand.get(i)[1]; List<Vec> w = a.room.pathThrough(p.pos, v);
            if (!w.isEmpty() && polyLen(p.pos, w) < 2.2 * (double) cand.get(i)[2] + 4) return v;
        }
        return cand.isEmpty() ? null : (Vec) cand.get(0)[1];
    }

    private Echo evade(long t) {
        if (!c.pFlee && cur == RUN) return fight(t, false);
        if (evadeTo == null || t >= evadeAt || dist(evadeTo) < 1.5) { flipped = !flipped; evadeTo = pickCell(cur); evadeAt = t + 15; p.way.clear(); }
        if (evadeTo == null) return fight(t, false);
        walk(evadeTo, true, t);
        return null;
    }

    // ---------- fight: micro controller ----------
    Echo fight(long t, boolean kite) {
        Echo tgt = null;
        for (Echo e : sense.vis()) if (tgt == null || Echo.flat(e.pos, p.pos) < Echo.flat(tgt.pos, p.pos)) tgt = e;
        if (tgt == null) {
            Th best = null; for (Th h : active) if (best == null || Echo.flat(h.pos, p.pos) < Echo.flat(best.pos, p.pos)) best = h;
            if (best != null) { Vec d = new Vec(best.pos.x() - p.pos.x(), 0, best.pos.z() - p.pos.z()).norm(); p.turn(d); if (kite) p.move(d.mul(-1), c.playerWalk); else if (Echo.flat(best.pos, p.pos) > 3) p.move(d, c.playerWalk); }
            return null;
        }
        double d = Echo.flat(tgt.pos, p.pos), reach = c.playerReach;
        Vec to = new Vec(tgt.pos.x() - p.pos.x(), 0, tgt.pos.z() - p.pos.z()).norm(), perp = new Vec(-to.z(), 0, to.x());
        boolean charged = p.charge >= p.cd();
        if (t >= mAt) { mAct = micro(tgt, d, to, kite, t); mAt = t + 5 + (p.rp == null ? 0 : p.rp.microJitter()); }
        prevD = d;
        p.turn(to);
        double wk = c.playerWalk;
        switch (mAct) {
            case 0 -> { boolean s = d > 5 && sprintOk(); p.sprint = s; if (d > reach - .3) p.move(to, s ? c.playerSprint : wk); }
            case 1, 2 -> p.move(to.mul(d > reach ? .7 : .1).add(perp.mul(mAct == 1 ? .8 : -.8)).norm(), wk * .9);
            case 3 -> p.move(to.mul(-1), wk * .95);
            case 5 -> { if (p.ph.ground && p.charge > p.cd() - 8) p.jumpReq = true; if (d > reach - .5) p.move(to, wk); }
            case 6 -> { p.blocking = true; p.move(to.mul(-1), c.playerSneak); }
            default -> { }
        }
        if (d <= reach && Math.abs(p.angleTo(tgt)) < 35 && charged && mAct != 6 && (mAct != 5 || !p.ph.ground && p.ph.vy < 0 || p.charge > p.cd() + 10)) return p.swing(tgt, p.sprint);
        return null;
    }

    private int micro(Echo tgt, double d, Vec to, boolean kite, long t) {
        int n4 = 0, n8 = 0; for (Th h : active) { double e = Echo.flat(h.pos, p.pos); if (e < 4) n4++; if (e < 8) n8++; }
        double reach = c.playerReach, windup = tgt.windup > 0 && (p.rp == null || p.rp.windupSeen(tgt, t)) ? (double) tgt.windup / Math.max(1, a.eWindup()) : 0, ch = Math.min(1, p.charge / p.cd());
        boolean charged = p.charge >= p.cd(), behind = a.room.solid(p.pos.bx() - (int) Math.signum(to.x() * 1.2), p.pos.by(), p.pos.bz() - (int) Math.signum(to.z() * 1.2));
        double[] pr = new double[7];
        pr[0] = d > reach - .3 ? .9 : .15;
        pr[1] = pr[2] = d <= reach + 1 ? charged ? .45 : .7 : .1;
        pr[1] += (t / 25) % 2 == 0 ? .01 : 0; pr[2] += (t / 25) % 2 == 0 ? 0 : .01;
        pr[3] = d < 1.8 || windup > 0 && !p.shieldOn ? .5 : .05;
        pr[4] = d <= reach && charged ? .8 : .1;
        pr[5] = d <= reach + .5 && ch > .6 && p.ph.ground ? .35 : 0;
        pr[6] = p.shieldOn && windup > 0 && d < reach + 1.5 ? 1 : p.shieldOn && n4 >= 2 ? .3 : 0;
        if (kite) { pr[3] *= 2.5; pr[0] *= .3; }
        if (v2) for (int i = 0; i < 7; i++) pr[i] *= wt[TH_MICRO + i];
        Vec lf = new Vec(-to.z(), 0, to.x());
        boolean wl = a.room.solid((int) Math.floor(p.pos.x() + lf.x() * 1.2), p.pos.by(), (int) Math.floor(p.pos.z() + lf.z() * 1.2)), wr = a.room.solid((int) Math.floor(p.pos.x() - lf.x() * 1.2), p.pos.by(), (int) Math.floor(p.pos.z() - lf.z() * 1.2));
        float[] x = flt(d / 8, p.angleTo(tgt) / 180, (prevD - d) * 2, windup, ch, p.stamina / 100, hp01(), n4 / 3.0, n8 / 4.0, behind ? 1 : 0, wl ? 1 : 0, wr ? 1 : 0);
        if (use.micro != null && c.pMicro) { double[] xx = dbl(x); for (int i = 0; i < 7; i++) pr[i] *= use.micro.factor(MICRO.get(i), xx); }
        int pick = 0; for (int i = 1; i < 7; i++) if (pr[i] > pr[pick]) pick = i;
        if (learning && c.pMicro && br.rng.nextDouble() < br.eps()) { do pick = br.rng.nextInt(7); while (pick == 6 && !p.shieldOn); }
        else if (p.rp != null && p.rp.microSlip()) { do pick = p.rp.rng.nextInt(7); while (pick == 6 && !p.shieldOn); } // realistic: a fumbled move
        mixU[pick]++;
        if (learning && c.pMicro) { uDec.add(new Dec(t, pick, x)); br.un[pick]++; }
        return pick;
    }

    // ---------- tools: bow, flint and steel, ender pearl (planner actions; the world applies the physics) ----------
    Th nearestTh() { Th best = null; for (Th h : active) if (best == null || Echo.flat(h.pos, p.pos) < Echo.flat(best.pos, p.pos)) best = h; return best; }

    /** Stand still and silent (the body makes no step sound), face the nearest known Echo and listen. */
    private Echo sneakStill(long t) {
        p.way.clear(); p.sneak = true;
        Th h = nearestTh();
        if (h != null) p.turn(new Vec(h.pos.x() - p.pos.x(), 0, h.pos.z() - p.pos.z()).norm());
        return null;
    }

    /** Bow: face the nearest seen Echo and draw (standing still); at full draw and on target the arrow flies (aim noise and arc are the world's). No target seen / no arrows = evade. */
    private Echo shoot(long t) {
        Echo tgt = null;
        for (Echo e : sense.vis()) if (e.hp > 0 && (tgt == null || Echo.flat(e.pos, p.pos) < Echo.flat(tgt.pos, p.pos))) tgt = e;
        if (tgt == null || p.arrows <= 0 || a.tools == null) { p.bowT = 0; return evade(t); }
        p.turn(new Vec(tgt.pos.x() - p.pos.x(), 0, tgt.pos.z() - p.pos.z()).norm());
        p.bowT++;
        if (p.bowT >= c.bowDraw) { a.tools.shoot(p, tgt, p.bowT); p.bowT = 0; }
        return null;
    }

    /** Flint and steel: fire on the ground two to four blocks towards the nearest known Echo (one use per 12 ticks); no fitting cell = evade. */
    private Echo lightFire(long t) {
        Th best = nearestTh();
        if (best == null || p.fires <= 0 || a.tools == null) return evade(t);
        Vec u = new Vec(best.pos.x() - p.pos.x(), 0, best.pos.z() - p.pos.z()).norm();
        p.turn(u);
        if (t < placeAt) return null;
        for (double r : new double[] {2.5, 3.5, 1.8, 4.2}) {
            int x = (int) Math.floor(p.pos.x() + u.x() * r), z = (int) Math.floor(p.pos.z() + u.z() * r);
            for (int dy = 0; dy >= -1; dy--) if (a.tools.light(p, x, p.pos.by() + dy, z, t)) { placeAt = t + 12; return null; }
        }
        return evade(t);
    }

    /** Ender pearl: the bearing is chosen among 16 by where the throw would land (far from the known Echoes, towards the goal); pitch and spread are random. */
    private Echo pearl(long t) {
        if (p.pearlFlying) return null;
        if (p.pearls <= 0 || a.tools == null) return evade(t);
        double range = Tools.pearlRange((Tools.PEARL_PITCH_LO + Tools.PEARL_PITCH_HI) / 2, 1.62), bestS = -1e18, bestA = 0;
        Vec goal = hasLoot ? exit() : p.goal;
        for (int k = 0; k < 16; k++) {
            double ang = k * Math.PI / 8, lx = p.pos.x() + Math.cos(ang) * range, lz = p.pos.z() + Math.sin(ang) * range;
            if (lx < a.room.x0 + 2 || lz < a.room.z0 + 2 || lx > a.room.x0 + a.room.w - 2 || lz > a.room.z0 + a.room.d - 2) continue;
            Vec l = new Vec(lx, p.pos.y(), lz);
            double dmin = 40; for (Th h : active) dmin = Math.min(dmin, Echo.flat(h.pos, l));
            double s = dmin - (hasLoot ? .5 : .15) * (goal == null ? 0 : Echo.flat(l, goal));
            if (s > bestS) { bestS = s; bestA = ang; }
        }
        if (bestS < -1e17) return evade(t);
        if (a.tools.throwPearl(p, Math.toDegrees(bestA), a.tools.pearlPitch(), nd < 9)) { evadeTo = null; routeTo = null; p.way.clear(); }
        return null;
    }

    /** Distance to the nearest lava or fire cell within 10 blocks, scaled to 0..1 (1 = none): the learner's hazard feature. */
    double hazardDist() {
        int px = p.pos.bx(), py = p.pos.by(), pz = p.pos.bz(); double best = 10;
        for (int dx = -10; dx <= 10; dx++) for (int dz = -10; dz <= 10; dz++) {
            if (dx * dx + dz * dz >= best * best) continue;
            for (int dy = -3; dy <= 1; dy++) if (a.room.hazard(px + dx, py + dy, pz + dz)) best = Math.min(best, Math.sqrt(dx * dx + dz * dz + dy * dy));
        }
        return best / 10;
    }

    /** Share of the four sides with a fence / gate within two cells at body height (1 = fully enclosed). */
    double fenceSides() {
        int px = p.pos.bx(), py = p.pos.by(), pz = p.pos.bz(), n = 0;
        int[][] d = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (int[] v : d) if (a.room.tall(px + v[0], py, pz + v[1]) || a.room.tall(px + 2 * v[0], py, pz + 2 * v[1])) n++;
        return n / 4.0;
    }

    // ---------- eat ----------
    void eat(long t) {
        if (++eatT < 32) return;
        eatT = 0;
        if (p.apples > 0) { p.apples--; p.absorb = 8; p.regenT = 100; }
        else if (p.foods > 0) { double g = Math.min(a.c.eatHeal, a.c.playerHealth - p.hp); p.hp += g; p.healW += g; p.foods--; p.food = Math.min(20, p.food + 8); p.sat = Math.min(p.food, p.sat + 4.8); }
    }

    // ---------- shelter: dig-in (1x1 shaft sealed overhead), pillar up, barricade ----------
    static final int DIG = 0, PILLAR = 1, BARR = 2, FEN = 3, DOR = 4;
    private int jumpAt, lastSh = -1;

    private long hold() { return v2 ? Math.round(160 * wt[TH_HOLD]) : 160; }

    private double leave() { return v2 ? 14 * wt[TH_LEAVE] : 14; }

    private boolean startShelter(long t) {
        if (shMode >= 0) return true;
        if (!c.pShelter || blocksLeft < 2) return false;
        boolean close = nd < 10;
        if (v2) { // the planner chose dig / pillar / barricade; only the real preconditions are re-checked
            boolean onStone = p.ph.ground && a.room.at(p.pos.bx(), p.pos.by() - 1, p.pos.bz()) == Room.STONE;
            if (cur == SHELTER) { if (blocksLeft < 3 || !onStone) return false; shMode = DIG; }
            else if (cur == PIL2) { if (blocksLeft < 4) return false; shMode = PILLAR; }
            else if (cur == FENCE2 || cur == DOOR2) { if (!c.fenceOn()) return false; shMode = cur == FENCE2 ? FEN : DOR; }
            else shMode = BARR;
        }
        else if (!close && blocksLeft >= 3 && p.ph.ground && a.room.at(p.pos.bx(), p.pos.by() - 1, p.pos.bz()) == Room.STONE) shMode = DIG;
        else if (nd >= 6 && blocksLeft >= 4) shMode = PILLAR;
        else shMode = BARR;
        lastSh = shMode;
        shPhase = 0; shN = 0; shBase = p.pos.by(); digAt = t; holdUntil = t + hold();
        shHit = 0; shProgAt = t; shProgY = shBase; shProgPhase = 0; shProgPlaced = placed; shProgN = 0;
        return true;
    }

    private Echo shelterTick(long t) {
        int x = p.pos.bx(), y = p.pos.by(), z = p.pos.bz();
        switch (shMode) {
            case DIG -> {
                if (shPhase == 0) { // break the floor twice (16 ticks a block), falling in
                    if (!p.ph.ground) return null;
                    if (t - digAt >= 16) { if (breakAt(x, y - 1, z, false)) { shN++; digAt = t; } else { shMode = -1; return null; } }
                    if (shN >= 2) shPhase = 1;
                } else if (shPhase == 1) { if (p.ph.ground && t >= placeAt && place(x, y + 2, z, true, t)) { shPhase = 2; holdUntil = t + hold(); } else if (blocksLeft <= 0) shMode = -1; }
                else if (shPhase == 2) { // hold: eat when hurt, leave when the Echoes are gone and the hold is up
                    if (v2) sealHold(t);
                    else { sealHold(t); if (t >= holdUntil && nd > leave()) { shPhase = 3; digAt = t; shN = 0; } }
                } else { // exit: break the seal, pillar up two blocks, walk out
                    if (a.room.at(x, y + 2, z) == Room.STONE) { if (t - digAt >= 16) breakAt(x, y + 2, z, false); return null; }
                    pillarStep(t, shBase);
                    if (y >= shBase || blocksLeft <= 0) shMode = -1;
                }
            }
            case PILLAR -> {
                if (shPhase == 0) { pillarStep(t, shBase + 4); if (y >= shBase + 4 || blocksLeft <= 0) { shPhase = 1; holdUntil = t + hold(); } }
                else if (shPhase == 1) { sealHold(t); if (!v2 && t >= holdUntil && nd > leave()) { shPhase = 2; digAt = t; } }
                else { // dismantle from the top
                    if (y <= shBase) { shMode = -1; return null; }
                    if (p.ph.ground && t - digAt >= 12) { breakAt(x, y - 1, z, false); digAt = t; }
                }
            }
            case FEN, DOR -> { // fence: three fence posts across the way to the nearest Echo (1.5 high, see-through); door: a closed door (opaque; the raider walks through it, Echoes never open it)
                Th best = nearestTh();
                if (best == null || shN >= 3) { shMode = -1; break; }
                Vec u = new Vec(best.pos.x() - p.pos.x(), 0, best.pos.z() - p.pos.z()).norm(), pp = new Vec(-u.z(), 0, u.x()); p.turn(u);
                if (t >= placeAt) {
                    int k = shN - 1, bx = (int) Math.floor(p.pos.x() + u.x() * 1.8 + pp.x() * k), bz = (int) Math.floor(p.pos.z() + u.z() * 1.8 + pp.z() * k);
                    if (shMode == DOR && k == 0) placeDoor(bx, y, bz, t); else placeAs(bx, y, bz, Room.FENCE, t);
                    shN++; placeAt = Math.max(placeAt, t + 4);
                }
                if (blocksLeft <= 0) shMode = -1;
            }
            default -> { // barricade: two blocks between me and the nearest Echo
                Th best = null; for (Th h : active) if (best == null || Echo.flat(h.pos, p.pos) < Echo.flat(best.pos, p.pos)) best = h;
                if (best != null) {
                    Vec u = new Vec(best.pos.x() - p.pos.x(), 0, best.pos.z() - p.pos.z()).norm(); p.turn(u);
                    int bx = (int) Math.floor(p.pos.x() + u.x() * 1.6), bz = (int) Math.floor(p.pos.z() + u.z() * 1.6);
                    place(bx, y, bz, false, t); place(bx, y + 1, bz, false, t);
                    if (a.room.solid(bx, y, bz) && a.room.solid(bx, y + 1, bz) || blocksLeft <= 0) shMode = -1;
                } else shMode = -1;
                if (!v2) { forced = RUN; forceUntil = t + 40; }
            }
        }
        if (shMode < 0) { cur = -1; nextPlan = t; }
        return null;
    }

    private void sealHold(long t) {
        if (p.hp < a.c.playerHealth - (v2 ? 4 * wt[TH_SEAL_EAT] : 4) && (p.foods > 0 || p.apples > 0)) eat(t);
        if (nd < leave()) holdUntil = Math.max(holdUntil, t + 40);
        if (t - digAt > 700) holdUntil = 0;
    }

    /** Jump and place a block under the feet when the cell below is free: one block up per ~12 ticks. */
    private void pillarStep(long t, int goalY) {
        int x = p.pos.bx(), y = p.pos.by(), z = p.pos.bz();
        if (y >= goalY) return;
        if (p.ph.ground) { if (t - jumpAt > 3) { p.jumpReq = true; jumpAt = (int) t; } }
        else if (!a.room.solid(x, y - 1, z) && p.pos.y() >= y && t >= placeAt) place(x, y - 1, z, true, t);
    }

    // ---------- round end ----------
    /** v2: the hand-set weights are learned per world. Each learning round plays theta + eps (eps = +-sigma per weight); the weights move along eps when the round return beat the running mean
     *  (normalised by its running spread): a score-function (SPSA / evolution-strategy) step on log-scales that start at the hand-set prior (theta = 0). */
    void tuneWeights() {
        double[] rs = br.rs;
        if (rs[2] >= 1) {
            double z = (roundR - rs[0]) / (Math.sqrt(rs[1]) + 1e-6);
            z = Math.max(-3, Math.min(3, z));
            for (int i = 0; i < TH_N; i++) br.theta[i] = Math.max(-2, Math.min(2, br.theta[i] + c.pTuneLr * z * eps[i] / c.pTuneSigma));
        }
        double al = Math.max(.05, 1 / (rs[2] + 1)), d = roundR - rs[0];
        rs[0] += al * d; rs[1] = (1 - al) * (rs[1] + al * d * d); rs[2]++;
        if (rs[2] < 3) rs[1] = Math.max(rs[1], 25);
    }

    /** Round end (v2): open attempts are scored (a death fails them all; one younger than TRIAL / 2 is censored), then the long-horizon credit
     *  (see TRIAL) and the journal. */
    void settleAttempts(long t, boolean died) {
        for (Att o : List.copyOf(open)) {
            o.got |= o.a == GO_EXIT && p.escaped || o.a == GRAB && hasLoot; // the round may end on the tick that achieved it
            if (died) { o.loss = Math.max(o.loss, 1); close(o, t, true); }
            else if (o.got || t - o.t0 >= TRIAL / 2) close(o, t, false);
            else open.remove(o);
        }
        long goal = p.escaped ? t : tLoot; // the escape happens at round end, the loot at tLoot
        Set<Integer> path = new HashSet<>(); // macros that actually ran in the 400 ticks before the goal: only they share its credit
        for (int k = 0; k < pathLog.size(); k++) { long s0 = pathLog.get(k)[0], e0 = k + 1 < pathLog.size() ? pathLog.get(k + 1)[0] : t; if (e0 >= goal - 400 && s0 <= goal) path.add((int) pathLog.get(k)[1]); }
        for (Att o : closed) {
            if (died && o.ok && t - o.t1 <= DIE_AFTER) o.late = -1;
            else if (!o.ok && o.loss < .5 && path.contains(o.a) && goal > o.t0 && goal - o.t0 <= LONG && !(died && t - goal <= DIE_AFTER)) o.late = Math.pow(.5, (goal - o.t0) / (double) LONG_HALF);
        }
        br.attempts(closed, t0 < 0 ? 0 : t0);
        closed.clear();
    }

    void endRound(boolean died) {
        if (ended) return;
        ended = true;
        restoreBlocks();
        if (bb != null) bb.remove();
        long t = Math.max(tick, 1);
        if (died) { rew(t, -15); if (v2 && closeSince >= 0) rewX(closeSince - 1, -15 * c.creditEngage); } else if (!hasLoot && !p.escaped) rew(t, -3);
        long[] et = new long[evT.size()]; double[] er = new double[evT.size()];
        if (v2) { // backdated credit events break the tick order the returns need
            Integer[] ord = new Integer[et.length]; for (int i = 0; i < ord.length; i++) ord[i] = i;
            Arrays.sort(ord, Comparator.comparingLong(evT::get));
            for (int i = 0; i < et.length; i++) { et[i] = evT.get(ord[i]); er[i] = evR.get(ord[i]); }
        } else for (int i = 0; i < et.length; i++) { et[i] = evT.get(i); er[i] = evR.get(i); }
        if (learning && v2) settleAttempts(t, died);
        if (learning) {
            long l0 = System.nanoTime();
            double gm = v2 ? c.pGamma : c.gamma;
            if (!v2) br.absorb(mDec.stream().mapToInt(Dec::a).toArray(), mDec.stream().mapToLong(Dec::t).toArray(), et, er, mDec.stream().map(Dec::x).toArray(float[][]::new), gm, br.mrows, br.mb, br.mn);
            br.absorb(uDec.stream().mapToInt(Dec::a).toArray(), uDec.stream().mapToLong(Dec::t).toArray(), et, er, uDec.stream().map(Dec::x).toArray(float[][]::new), gm, br.urows, br.ub, br.un);
            if (v2) tuneWeights();
            br.rounds++;
            if (br.rounds % c.retrainEvery == 0) br.retrain();
            if (c.league && br.rounds % c.leagueEvery == 0) br.league.add(br.snapshot());
            PS[PS_LEARN].addAndGet(System.nanoTime() - l0);
        }
        String out = died ? "dead" : p.escaped ? "escaped" : hasLoot ? "looted" : "timeout";
        StringBuilder row = new StringBuilder();
        row.append(a.round).append(',').append(pers).append(',').append(p.tier).append(',').append(out).append(',').append(hasLoot ? 1 : 0).append(',').append(p.escaped ? 1 : 0).append(',').append(died ? 1 : 0)
            .append(',').append(p.kills).append(',').append(tick).append(',').append(tLoot).append(',').append(String.format(Locale.ROOT, "%.1f,%.1f,%.1f,%.3f", dealtSum, takenSum, Math.max(0, p.hp), br.eps()))
            .append(',').append(br.version).append(',').append(leagueRound ? 1 : 0).append(',').append(placed).append(',').append(bb == null ? 0 : bb.trips).append(',').append(bb == null ? 0 : bb.flees);
        for (int v : mixA) row.append(',').append(v);
        for (int v : mixU) row.append(',').append(v);
        StringBuilder head = new StringBuilder("round,personality,gear,outcome,looted,escaped,dead,kills,ticks,t_loot,dealt,taken,hp,eps,model,league,placed,base_trips,base_flees");
        for (String s : acts(c)) head.append(",m_").append(s);
        for (String s : MICRO) head.append(",u_").append(s);
        br.csv(row.toString(), head.toString());
    }
}
