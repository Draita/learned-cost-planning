package goapmod;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.util.*;
import lastnative.echo.Activity;
import lastnative.echo.Fact;
import lastnative.echo.Pressure;
import lastnative.goap.Actions.Forecast;
import lastnative.goap.MoaCost;
import lastnative.mod.LastNative;

/** Totals and curves over all Echoes, for /echo stats, /echo trace and the dashboard. Server thread only. */
final class Metrics {
    static final int SAMPLE = 600, KEEP = 240;
    private final Session s;
    long detections, deaths;
    double dealt, taken;
    private final Deque<JsonObject> curve = new ArrayDeque<>();

    Metrics(Session s) { this.s = s; }

    private Map<String, MoaCost> learners() {
        Map<String, MoaCost> m = new LinkedHashMap<>();
        m.put("hunter", s.hunterMoa);
        m.put("director", s.directorMoa);
        m.put("bot", s.botMoa);
        m.put("talk", s.talkMoa);
        m.put("territory", s.territoryMoa);
        return m;
    }

    private double mspt() { return s.server.getAverageTickTimeNanos() / 1e6; }

    private long hunting() { return s.minds().stream().filter(m -> m.behaviour.activity == Activity.HUNT).count(); }

    private long live() { return LastNative.ACTORS == null ? 0 : LastNative.ACTORS.all().size(); }

    void tick(int t) {
        if (t % SAMPLE != 0) return;
        var j = new JsonObject();
        j.addProperty("tick", t);
        learners().forEach((name, moa) -> {
            var st = moa.stats();
            j.addProperty(name + "Outcomes", moa.outcomes());
            j.addProperty(name + "Brier", st.brier());
            j.addProperty(name + "LogLoss", st.logLoss());
            j.addProperty(name + "RateBrier", st.rateBrier());
        });
        j.addProperty("damageDealt", dealt);
        j.addProperty("damageTaken", taken);
        j.addProperty("detections", detections);
        j.addProperty("mspt", mspt());
        curve.addLast(j);
        if (curve.size() > KEEP) curve.pollFirst();
    }

    /** Top 6 signals by sent: NAME=sent/delivered/consumed, joined with |. */
    String signals() {
        return s.comms.stats().entrySet().stream().sorted((a, b) -> Long.compare(b.getValue()[0], a.getValue()[0])).limit(6)
            .map(e -> e.getKey() + "=" + e.getValue()[0] + "/" + e.getValue()[1] + "/" + e.getValue()[2]).collect(java.util.stream.Collectors.joining("|"));
    }

    /** Veto log by owner:reason, most frequent first (the log keeps the last 200). */
    String why() {
        var n = new java.util.TreeMap<String, Integer>();
        for (var v : s.pressure.vetoes()) n.merge(v.owner() + ":" + v.reason().replace(' ', '_'), 1, Integer::sum);
        return n.entrySet().stream().sorted((a, b) -> b.getValue() - a.getValue()).limit(4).map(e -> e.getKey() + "=" + e.getValue()).collect(java.util.stream.Collectors.joining("|"));
    }

    /** One machine readable line. */
    String line() {
        var c = s.comms;
        String ecology = s.ecology == null ? "off" : s.ecology.suspended ? "suspended" : s.ecology.records() + "/" + s.ecology.regions() + "/" + s.ecology.territoryStats();
        return String.format(Locale.ROOT, "echostats=live:%d,hunting:%d,deaths:%d,detections:%d,dealt:%.1f,taken:%.1f,vetoes:%d,msgs:%d/%d/%d/%d,learning:%s,outcomes:%d/%d/%d,mspt:%.1f",
            live(), hunting(), deaths, detections, dealt, taken, s.pressure.vetoes().size(), c.sent, c.delivered, c.consumed, c.dropped,
            s.hunterMoa.mode().name().toLowerCase(Locale.ROOT), s.hunterMoa.outcomes(), s.directorMoa.outcomes(), s.botMoa.outcomes(), mspt()) + ",ecology:" + ecology + ",signals:" + signals() + ",why:" + why();
    }

    /** What one Echo is doing and why. */
    String trace(String prefix) {
        Mind m = s.minds().stream().filter(x -> x.ov.o.id.startsWith(prefix.toLowerCase(Locale.ROOT))).findFirst().orElse(null);
        if (m == null) return "echotrace=unknown " + prefix;
        var b = m.behaviour;
        var body = m.body();
        var plan = m.creature == null ? null : m.creature.plan();
        long now = LastNative.ACTORS.clock();
        List<String> out = new ArrayList<>();
        out.add("echotrace=" + m.id() + " activity=" + b.activity + " tick=" + now + " health=" + (body == null ? "none" : String.format(Locale.ROOT, "%.1f", body.getHealth()))
            + " forced=" + b.forced + " prey=" + (b.prey == null ? "none" : b.prey.toString().substring(0, 8)));
        out.add("hunt goal " + (plan == null ? "none" : plan.goal().name() + " | " + String.join(" > ", plan.steps().stream().map(a -> a.name()).toList()))
            + "; idle goal " + b.goal + ", step " + b.step);
        out.add("intent " + (m.issued == null ? "none" : m.issued.act() + " " + m.issued.reason()));
        for (Fact f : b.facts.all().stream().limit(6).toList())
            out.add(String.format(Locale.ROOT, "belief %s %s at %.1f %.1f %.1f p %.2f %s age %d", f.kind(), f.subject().toString().substring(0, 8), f.at().x(), f.at().y(), f.at().z(),
                f.confidence(), f.source(), now - f.seenTick()));
        if (m.creature != null) for (Forecast f : m.creature.beliefs().stream().limit(3).toList())
            out.add(String.format(Locale.ROOT, "forecast %s at %.1f %.1f %.1f p %.2f", f.source(), f.pos().x(), f.pos().y(), f.pos().z(), f.p()));
        var vetoes = s.pressure.vetoes().stream().filter(v -> b.uid.equals(v.echo())).toList();
        for (Pressure.Veto v : vetoes.subList(Math.max(0, vetoes.size() - 4), vetoes.size()))
            out.add("veto " + v.owner() + " tick " + v.tick() + " " + v.reason());
        return String.join("\n", out);
    }

    JsonObject json() {
        var j = new JsonObject();
        var totals = new JsonObject();
        totals.addProperty("live", live());
        totals.addProperty("hunting", hunting());
        totals.addProperty("deaths", deaths);
        totals.addProperty("detections", detections);
        totals.addProperty("damageDealt", dealt);
        totals.addProperty("damageTaken", taken);
        totals.addProperty("messagesSent", s.comms.sent);
        totals.addProperty("messagesDelivered", s.comms.delivered);
        totals.addProperty("messagesConsumed", s.comms.consumed);
        totals.addProperty("messagesDropped", s.comms.dropped);
        totals.addProperty("mspt", mspt());
        totals.addProperty("planDeferred", s.planBudget.deferred); // replans pushed to a later tick by the shared planning budget
        totals.addProperty("signals", signals());
        j.add("totals", totals);
        var learning = new JsonObject();
        learners().forEach((name, moa) -> {
            var st = moa.stats();
            var l = new JsonObject();
            l.addProperty("mode", moa.mode().name());
            l.addProperty("outcomes", moa.outcomes());
            l.addProperty("scored", st.n());
            l.addProperty("brier", st.brier());
            l.addProperty("rateBrier", st.rateBrier());
            l.addProperty("logLoss", st.logLoss());
            l.addProperty("rateLogLoss", st.rateLogLoss());
            l.addProperty("fallback", st.fallback());
            var arms = new JsonObject();
            st.arms().forEach((k, a) -> arms.addProperty(k, "support " + a.support() + ", worked " + a.worked() + ", censored " + a.censored() + ", other " + a.other()));
            l.add("support", arms);
            learning.add(name, l);
        });
        j.add("learning", learning);
        var vetoes = new JsonArray();
        var all = s.pressure.vetoes();
        for (Pressure.Veto v : all.subList(Math.max(0, all.size() - 10), all.size()))
            vetoes.add(v.owner() + " " + v.echo().toString().substring(0, 8) + " tick " + v.tick() + " " + v.reason());
        j.add("vetoes", vetoes);
        var points = new JsonArray();
        curve.forEach(points::add);
        j.add("curve", points);
        return j;
    }
}
