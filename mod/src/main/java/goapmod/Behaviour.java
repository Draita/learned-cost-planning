package goapmod;

import java.util.*;
import lastnative.core.Api.Drive;
import lastnative.core.Api.Intent;
import lastnative.core.Api.Vec;
import lastnative.core.Api.WorldView;
import lastnative.core.Config;
import lastnative.echo.Comms;
import lastnative.echo.EchoBehaviour;
import lastnative.echo.Population;
import lastnative.echo.Pressure;
import lastnative.echo.Talk;
import lastnative.goap.HuntBrain;
import lastnative.mod.ModSounds;
import lastnative.mod.Overseer;
import net.minecraft.sounds.SoundSource;

/**
 * The mod side of an Echo's behaviour: all decisions live in the Minecraft-free {@link EchoBehaviour} (shared with the
 * Arena); this only wires it to the entity, the session and the world. Server thread only.
 */
final class Behaviour extends EchoBehaviour {
    Behaviour(Mind m) { super(new MindHost(m)); }

    /** EchoBehaviour's view of one Mind. */
    private record MindHost(Mind m) implements Host {
        public UUID id() { return UUID.fromString(m.ov.o.id); }
        public String dim() { return m.ov.o.dim; }
        public Vec home() { return m.ov.o.home; }
        public long clock() { return m.ov.actors == null ? 0 : m.ov.actors.clock(); }
        public long tick() { return m.ov.o.tick; }
        public boolean peaceful() { return m.ov.actors.peaceful(); }
        public double drive(Drive d) { return m.ov.o.d(d); }
        public void drive(Drive d, double v) { m.ov.o.d(d, v); }
        public Config config() { return m.ov.c; }
        public WorldView world() { return m.ov.wv; }
        public HuntBrain creature() { return m.creature; }
        public Intent issued() { return m.issued; }
        public double health() { var b = m.body(); return b == null ? 1 : b.getHealth() / b.getMaxHealth(); }
        public void heal(double hp) { var b = m.body(); if (b != null) b.heal((float) hp); }
        public void cry() {
            var b = m.body();
            if (b != null) b.level().playSound(null, b.getX(), b.getY(), b.getZ(), ModSounds.HURT, SoundSource.HOSTILE, 1.5f, .6f);
        }
        /** Calls A..F: the same vanilla sound at six pitches (sounds.json), A low to D high, E and F quieter replies; the same vanilla sound at two pitches (sounds.json), heard by the player as well as by packmates (Comms.call). */
        public void signal(int which, long now) {
            var b = m.body();
            if (b != null) b.level().playSound(null, b.getX(), b.getY(), b.getZ(), ModSounds.SIGNALS[which], SoundSource.HOSTILE, 1.2f, 1f);
        }
        public Pressure pressure() { return m.s.pressure; }
        public Comms comms() { return m.s.comms; }
        public Talk talk() { return m.s.talk; }
        public List<Comms.Listener> listeners() { return m.s.listeners(); }
        public Comms.Sent say(Talk.Out o, long now) { return m.s.say(m, o, now); }
        public Population.Key territory() { return m.s.territory(m); }
        public List<Other> others() {
            List<Other> out = new ArrayList<>();
            for (Mind o : m.s.minds()) {
                var ob = o.body();
                if (o == m || ob == null) continue;
                out.add(new Other(o.behaviour.uid, m.s.territory(o), Overseer.vec(ob.position()), Overseer.vec(ob.getEyePosition()),
                    ob.getHealth() / ob.getMaxHealth(), o.behaviour.activity.name(), o.ov.o.dim));
            }
            return out;
        }
        public boolean isEcho(UUID id) { return m.s.minds().stream().anyMatch(o -> o.behaviour.uid.equals(id)); }
        public int deaths(UUID prey, String side) { return m.s.hunterMoa.deaths(prey, side); }
        /** Relative to its neutral .35 (a recent defeat cuts it to a quarter, then it ramps back). */
        public double aggression() {
            return m.s.ecology == null || m.body() == null ? 1 : m.s.ecology.aggression(m.ov.o.home != null ? m.ov.o.home : Overseer.vec(m.body().position())) / .35;
        }
        public boolean colonyAt(Vec at) { return m.s.ecology != null && m.s.ecology.colonyAt(at); }
        public void detected() { m.s.metrics.detections++; }
        public void traceIn(String s) { m.s.traceIn(id(), s); }
        public void traceOut(String s) { m.s.traceOut(id(), s); }
        public void useful(UUID msg) { m.s.useful(msg); }
        public void regroup(Vec player, long now) { if (m.s.ecology != null) m.s.ecology.regroup(id()); }
        public lastnative.goap.MoaCost breakOffMoa() { return m.s.breakOffMoa; }
    }
}
