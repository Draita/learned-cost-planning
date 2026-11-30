package lastnative.echo;

import lastnative.core.Api.Vec;
import lastnative.echo.Explore.Place;
import lastnative.echo.Virtual.Attempt;
import lastnative.echo.Virtual.Step;
import java.util.*;

/**
 * Event-cadence advance of a virtual Echo on world game time. Same planner, walking speed times terrain cost, a work cap per
 * call with the remainder carried. Position only changes by walking: no teleport, no chunk access, no player perception.
 */
public final class VirtualSim {
    private VirtualSim() {}
    /** Blocks per tick. */
    public static final double WALK = .2;
    public static final double CELL = 16, UNKNOWN_COST = 2, ERROR_PER_BLOCK = .1, MAX_ERROR = 64;
    static final double HEAL = Virtual.MAX_HEALTH / 6000.0;

    /** Movement cost per 16 block column, filled only from chunks that were loaded. Feasibility only, never knowledge. */
    public static final class Terrain {
        private final Map<String, Float> cost = new HashMap<>();
        private static String key(String dim, double x, double z) { return dim + "|" + (int) Math.floor(x / CELL) + "|" + (int) Math.floor(z / CELL); }
        /** c >= 1; negative = cannot be walked. */
        public void record(String dim, double x, double z, float c) { cost.put(key(dim, x, z), c); }
        public Float cost(String dim, double x, double z) { return cost.get(key(dim, x, z)); }
        Map<String, Float> entries() { return cost; }
    }

    public record Result(Virtual state, int work) {}

    public static Result advance(Virtual v, long now, Terrain terrain, int maxWork) {
        Vec pos = v.pos();
        double error = v.posError(), health = v.health();
        long t = v.lastSimTick(), started = v.stepStarted(), rng = v.rngState();
        Explore.Objective objective = v.objective();
        Activity activity = v.activity();
        List<Step> plan = new ArrayList<>(v.plan());
        int work = 0;
        while (t < now && work < maxWork) {
            work++;
            if (objective != null && objective.expiry() <= t) { objective = null; plan.clear(); }
            if (plan.isEmpty()) {
                rng = Population.mix(rng);
                plan = steps(v.dim(), terrain, pos, health, objective, rng, t);
                started = t;
                activity = health < Virtual.MAX_HEALTH * .35 ? Activity.RECOVER : Activity.EXPLORE;
            }
            Step s = plan.get(0);
            long budget = now - t;
            boolean finished;
            if (s.to() != null) {
                double dx = s.to().x() - pos.x(), dz = s.to().z() - pos.z(), dist = Math.hypot(dx, dz);
                double ux = dist < 1e-9 ? 0 : dx / dist, uz = dist < 1e-9 ? 0 : dz / dist;
                double seg = Math.min(dist, Math.min(toEdge(pos.x(), ux), toEdge(pos.z(), uz)) + 1e-4);
                // cost of the column being crossed, sampled inside the segment
                Float known = terrain.cost(v.dim(), pos.x() + ux * seg / 2, pos.z() + uz * seg / 2);
                if (known != null && known < 0) { // estimate wrong: fail and wait, never pass through
                    if (s.action().equals("go-" + Place.OBJECTIVE)) objective = null;
                    plan = new ArrayList<>(List.of(new Step("blocked", null, 200)));
                    started = t;
                    continue;
                }
                double speed = WALK / (known == null ? UNKNOWN_COST : Math.max(1, known));
                long need = (long) Math.ceil(seg / speed - 1e-9);
                double walked = need <= budget ? seg : budget * speed;
                t += Math.min(need, budget);
                pos = new Vec(pos.x() + ux * walked, pos.y(), pos.z() + uz * walked);
                if (known == null) error = Math.min(MAX_ERROR, error + walked * ERROR_PER_BLOCK);
                finished = dist - walked < 1e-3;
            } else {
                long d = Math.min(s.left(), budget);
                t += d;
                boolean healing = s.action().equals("rest") || s.action().equals("recover");
                if (healing) health = Math.min(Virtual.MAX_HEALTH, health + d * HEAL);
                finished = s.left() - d <= 0;
                if (!finished) plan.set(0, new Step(s.action(), null, s.left() - d));
            }
            if (finished) {
                plan.remove(0);
                started = t;
                if (s.action().equals("execute")) objective = null;
            }
        }
        v.memory().expire(t);
        long at = t;
        List<Attempt> open = v.open().stream().filter(a -> a.deadline() > at).toList(); // the rest are censored: no label
        return new Result(new Virtual(v.id(), v.dim(), pos, (float) error, (float) health, activity, objective, List.copyOf(plan),
            started, t, v.memory(), rng, open), work);
    }

    /** Distance along the direction to the next column edge on one axis. */
    private static double toEdge(double x, double u) {
        if (Math.abs(u) < 1e-9) return Double.MAX_VALUE;
        double edge = u > 0 ? (Math.floor(x / CELL) + 1) * CELL : (Math.ceil(x / CELL) - 1) * CELL;
        return (edge - x) / u;
    }

    private static List<Step> steps(String dim, Terrain terrain, Vec pos, double health, Explore.Objective objective, long rng, long t) {
        double angle = Population.unit(rng) * Math.PI * 2, c = Math.cos(angle), s = Math.sin(angle);
        Map<Place, Vec> at = new EnumMap<>(Place.class);
        at.put(Place.COVER, pos.add(c * 8, 0, s * 8));
        at.put(Place.FRONTIER, pos.add(c * 48, 0, s * 48));
        at.put(Place.ROAM, pos.add(s * 16, 0, c * 16));
        if (objective != null) at.put(Place.OBJECTIVE, objective.target());
        Map<Place, Double> distance = new EnumMap<>(Place.class);
        at.forEach((k, p) -> distance.put(k, Math.min(256, Math.hypot(p.x() - pos.x(), p.z() - pos.z())))); // capped: long marches stay worth doing
        var world = new Explore.World(1, health / Virtual.MAX_HEALTH, .5, false, false, 0, objective, false, distance, t);
        List<Step> out = new ArrayList<>();
        for (var a : Explore.plan(world, x -> 1).steps()) {
            Vec target = a.name().startsWith("go-") ? at.get(Place.valueOf(a.name().substring(3))) : null;
            if (target != null && a.name().equals("go-" + Place.OBJECTIVE) && !Route.clear(terrain, dim, pos, target)) { // detour along the route
                List<Vec> way = Route.plan(terrain, dim, pos, target);
                if (way == null) out.add(new Step("blocked", null, 200)); // no known route: wait, never pass through
                else for (Vec w : way) out.add(new Step("go-route", w, 0));
            }
            else if (target != null) out.add(new Step(a.name(), target, 0));
            else out.add(new Step(a.name(), null, a.name().equals("recover") ? (long) Math.ceil((Virtual.MAX_HEALTH - health) / HEAL) : 200));
        }
        return out;
    }
}
