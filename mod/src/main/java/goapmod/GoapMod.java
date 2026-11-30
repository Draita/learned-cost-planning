package goapmod;

import com.mojang.brigadier.arguments.DoubleArgumentType;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.mojang.brigadier.context.CommandContext;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.function.Function;
import lastnative.goap.NpcGoap;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.Style;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Entry point: /echo commands, the 127.0.0.1 dashboard server and the tick hook. Server thread only, except the HTTP thread which reads json. */
public final class GoapMod implements ModInitializer {
    static final Logger LOG = LoggerFactory.getLogger("goapmod");
    static final int PORT = 8766;
    static final String URL = "http://127.0.0.1:" + PORT + "/";
    static volatile String json = "{\"active\":false}";
    static Session session;
    static HttpServer http;
    static byte[] page;

    @Override public void onInitialize() {
        ServerLifecycleEvents.SERVER_STARTED.register(s -> { session = new Session(s); startHttp(); });
        ServerLifecycleEvents.SERVER_STOPPING.register(s -> { if (session != null) { session.stop(); session.close(); } stopHttp(); session = null; });
        ServerTickEvents.END_SERVER_TICK.register(s -> { if (session != null) session.tick(); });
        ServerLivingEntityEvents.AFTER_DEATH.register((e, source) -> { if (session != null) session.damaged(e, source, 0, true); }); // killing blows skip AFTER_DAMAGE
        CommandRegistrationCallback.EVENT.register((d, ctx, env) -> d.register(root()));
    }

    /** Called from LivingEntityMixin. */
    public static void damaged(net.minecraft.world.entity.LivingEntity e, net.minecraft.world.damagesource.DamageSource src, float taken) { if (session != null) session.damaged(e, src, taken, e.getHealth() <= 0); }

    private static LiteralArgumentBuilder<CommandSourceStack> root() {
        var mode = Commands.literal("mode");
        for (Session.Ctl m : Session.Ctl.values()) mode.then(Commands.literal(m.name().toLowerCase(Locale.ROOT)).executes(c -> run(c, p -> session.mode(m))));
        for (var l : lastnative.goap.MoaCost.Learning.values()) mode.then(Commands.literal(l.name().toLowerCase(Locale.ROOT)).executes(c -> run(c, p -> session.learning(l))));
        return Commands.literal("echo").requires(s -> s.hasPermission(2))
            .then(Commands.literal("stats").executes(c -> run(c, p -> session.metrics.line())))
            .then(Commands.literal("reload").executes(c -> run(c, p -> session.reload())))
            .then(Commands.literal("trace")
                .then(Commands.literal("all").executes(c -> run(c, p -> session.traceAll(true)))
                    .then(Commands.literal("on").executes(c -> run(c, p -> session.traceAll(true))))
                    .then(Commands.literal("off").executes(c -> run(c, p -> session.traceAll(false)))))
                .then(Commands.argument("id", StringArgumentType.word()).executes(c -> run(c, p -> session.metrics.trace(StringArgumentType.getString(c, "id"))))))
            .then(Commands.literal("summon").executes(c -> run(c, p -> session.summon(p))))
            .then(Commands.literal("spawn").then(Commands.argument("n", IntegerArgumentType.integer(1, 32)).executes(c -> run(c, p -> session.spawn(p, IntegerArgumentType.getInteger(c, "n"))))))
            .then(Commands.literal("hunt").executes(c -> run(c, p -> session.hunt(p))))
            .then(Commands.literal("start").executes(c -> run(c, p -> session.start())))
            .then(Commands.literal("stop").executes(c -> run(c, p -> session.stop())))
            .then(Commands.literal("here").executes(c -> run(c, p -> session.here(p))))
            .then(Commands.literal("debug").executes(c -> run(c, p -> session.debug())))
            .then(Commands.literal("status").executes(c -> run(c, p -> session.status(p))))
            .then(Commands.literal("reset").executes(c -> run(c, p -> session.reset()))
                .then(Commands.literal("learning").executes(c -> run(c, p -> session.resetLearning()))))
            .then(mode)
            .then(Commands.literal("probe").executes(c -> run(c, p -> session.probe(p))))
            .then(Commands.literal("npc").then(Commands.argument("goal", StringArgumentType.word()).then(Commands.argument("facts", StringArgumentType.word())
                .then(Commands.argument("costs", StringArgumentType.greedyString()).executes(c -> run(c, p -> npc(StringArgumentType.getString(c, "goal"),
                    StringArgumentType.getString(c, "facts"), StringArgumentType.getString(c, "costs"))))))))
            .then(Commands.literal("npclearn").then(Commands.argument("action", StringArgumentType.word()).then(Commands.argument("worked", StringArgumentType.word())
                .then(Commands.argument("situation", StringArgumentType.greedyString()).executes(c -> run(c, p -> npclearn(StringArgumentType.getString(c, "action"),
                    StringArgumentType.getString(c, "worked"), StringArgumentType.getString(c, "situation"))))))))
            .then(Commands.literal("moa").executes(c -> run(c, p -> session.moaLine())))
            .then(Commands.literal("see").executes(c -> run(c, p -> see(p))))
            .then(Commands.literal("at").then(Commands.argument("x", DoubleArgumentType.doubleArg()).then(Commands.argument("y", DoubleArgumentType.doubleArg())
                .then(Commands.argument("z", DoubleArgumentType.doubleArg()).executes(c -> run(c, p -> session.at(p,
                    DoubleArgumentType.getDouble(c, "x"), DoubleArgumentType.getDouble(c, "y"), DoubleArgumentType.getDouble(c, "z"))))))))
            .then(Commands.literal("tune").then(Commands.argument("name", StringArgumentType.word()).then(Commands.argument("value", DoubleArgumentType.doubleArg()).executes(c -> run(c, p ->
                lastnative.goap.Tune.set(StringArgumentType.getString(c, "name"), DoubleArgumentType.getDouble(c, "value")) ? "goaptune=ok" : "goaptune=unknown")))))
            .then(Commands.literal("record").then(Commands.argument("path", StringArgumentType.greedyString())
                .executes(c -> run(c, p -> session.record(StringArgumentType.getString(c, "path"))))))
            .then(Commands.literal("episode").then(Commands.argument("scenario", StringArgumentType.word())
                .then(Commands.argument("id", StringArgumentType.word())
                .executes(c -> run(c, p -> session.episode(StringArgumentType.getString(c, "scenario"), StringArgumentType.getString(c, "id")))))))
            .then(memory())
            .then(Commands.literal("dashboard").executes(c -> {
                c.getSource().sendSuccess(() -> Component.literal(URL).setStyle(Style.EMPTY.withClickEvent(new ClickEvent(ClickEvent.Action.OPEN_URL, URL))), false);
                return 1;
            }));
    }

    /** goap memory, and goap memory save|load|reset|on|off. */
    private static LiteralArgumentBuilder<CommandSourceStack> memory() {
        var m = Commands.literal("memory").executes(c -> run(c, p -> session.memory("")));
        for (String word : List.of("save", "load", "reset", "on", "off", "forgetplaces")) m.then(Commands.literal(word).executes(c -> run(c, p -> session.memory(word))));
        return m;
    }

    /** goap npc: "goapnpc=a,b,c" (empty after = no plan), "goapnpc=error" on bad goal, facts or costs. */
    static String npc(String goal, String facts, String costs) {
        try {
            String[] halves = costs.split(";"); // costs, then optionally the bot's situation numbers for MOA
            double[] c = numbers(halves[0]);
            if (halves.length > 1 && session != null) c = NpcGoap.weigh(c, session.botMoa, numbers(halves[1]));
            return "goapnpc=" + String.join(",", NpcGoap.plan(goal, facts, c));
        } catch (RuntimeException e) {
            return "goapnpc=error";
        }
    }

    private static double[] numbers(String list) {
        return Arrays.stream(list.trim().split(",")).mapToDouble(s -> Double.parseDouble(s.trim())).toArray();
    }

    /** goap npclearn: the bot reports whether an action worked, with the situation it was chosen in. */
    static String npclearn(String action, String worked, String situation) {
        if (session == null) return "goapmoa=error";
        try {
            session.botMoa.learn(action, numbers(situation), worked.equals("1"));
            return "goapmoa=ok";
        } catch (RuntimeException e) {
            return "goapmoa=error";
        }
    }

    private record Hit(double d2, int x, int y, int z, char k) {}

    /** goap see: 33x33 ground heights around the player's block plus visible logs (L) and ores (O) in the view cone, nearest first, max 150. */
    static String see(ServerPlayer p) {
        if (p == null) return "goapsee=none";
        ServerLevel lv = p.serverLevel();
        BlockPos at = p.blockPosition();
        int x0 = at.getX() - 16, z0 = at.getZ() - 16;
        StringBuilder h = new StringBuilder();
        for (int z = 0; z < 33; z++) for (int x = 0; x < 33; x++) {
            int y = lv.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x0 + x, z0 + z);
            FluidState f = lv.getBlockState(new BlockPos(x0 + x, y - 1, z0 + z)).getFluidState();
            if (h.length() > 0) h.append(',');
            h.append(y).append(f.is(FluidTags.WATER) ? "w" : f.is(FluidTags.LAVA) ? "l" : "");
        }
        Vec3 eye = p.getEyePosition(), look = p.getLookAngle();
        double hl = Math.hypot(look.x, look.z), pitch = Math.atan2(look.y, hl), maxPitch = Math.toRadians(45);
        int ex = (int) Math.floor(eye.x), ey = (int) Math.floor(eye.y), ez = (int) Math.floor(eye.z);
        BlockPos.MutableBlockPos m = new BlockPos.MutableBlockPos();
        List<Hit> cand = new ArrayList<>();
        for (int x = ex - 24; x <= ex + 24; x++) for (int y = ey - 24; y <= ey + 24; y++) for (int z = ez - 24; z <= ez + 24; z++) {
            double dx = x + .5 - eye.x, dy = y + .5 - eye.y, dz = z + .5 - eye.z, d2 = dx * dx + dy * dy + dz * dz, hd = Math.hypot(dx, dz);
            if (d2 > 576 || d2 < 1e-6) continue;
            if (hl > 1e-6 && hd > 1e-6 && look.x * dx + look.z * dz < .5 * hl * hd) continue; // yaw more than 60 degrees off
            if (Math.abs(Math.atan2(dy, hd) - pitch) > maxPitch) continue;
            BlockState s = lv.getBlockState(m.set(x, y, z));
            char k = s.is(BlockTags.LOGS) ? 'L' : isOre(s) ? 'O' : 0;
            if (k != 0) cand.add(new Hit(d2, x, y, z, k));
        }
        cand.sort(Comparator.comparingDouble(Hit::d2));
        List<String> out = new ArrayList<>();
        for (Hit t : cand) {
            if (out.size() == 150) break;
            if (clear(lv, eye, t)) out.add(t.x() + "," + t.y() + "," + t.z() + "," + t.k());
        }
        return "goapsee=" + x0 + "," + z0 + ";" + h + ";" + String.join("|", out);
    }

    private static boolean isOre(BlockState s) { return BuiltInRegistries.BLOCK.getKey(s.getBlock()).getPath().endsWith("_ore"); }

    /** Hand-rolled ray from eye to block centre, 0.2 steps. Leaves and non-solid blocks (water, glass) do not block; other solid blocks do. */
    private static boolean clear(ServerLevel lv, Vec3 eye, Hit t) {
        Vec3 d = new Vec3(t.x() + .5, t.y() + .5, t.z() + .5).subtract(eye);
        int n = (int) (Math.sqrt(t.d2()) / .2);
        BlockPos target = new BlockPos(t.x(), t.y(), t.z()), start = BlockPos.containing(eye);
        BlockPos last = null;
        for (int i = 1; i < n; i++) {
            BlockPos bp = BlockPos.containing(eye.add(d.scale(i / (double) n)));
            if (bp.equals(last)) continue;
            last = bp;
            if (bp.equals(target) || bp.equals(start)) continue;
            BlockState s = lv.getBlockState(bp);
            if (!s.isAir() && !s.is(BlockTags.LEAVES) && s.isSolidRender(lv, bp)) return false;
        }
        return true;
    }

    private static int run(CommandContext<CommandSourceStack> c, Function<ServerPlayer, String> f) {
        String out = session == null ? "server not running" : f.apply(c.getSource().getPlayer());
        c.getSource().sendSuccess(() -> Component.literal(out), false);
        return 1;
    }

    private static void startHttp() {
        try {
            page = GoapMod.class.getResourceAsStream("/goapmod/dashboard.html").readAllBytes();
            http = HttpServer.create(new InetSocketAddress("127.0.0.1", PORT), 0);
            http.createContext("/", ex -> {
                boolean data = ex.getRequestURI().getPath().equals("/data");
                byte[] b = data ? json.getBytes(StandardCharsets.UTF_8) : page;
                ex.getResponseHeaders().set("Content-Type", data ? "application/json" : "text/html; charset=utf-8");
                ex.getResponseHeaders().set("Cache-Control", "no-store");
                ex.sendResponseHeaders(200, b.length);
                try (OutputStream out = ex.getResponseBody()) { out.write(b); }
            });
            http.start();
            LOG.info("goap dashboard at {}", URL);
        } catch (IOException e) { LOG.warn("goap dashboard not started: {}", e.getMessage()); }
    }

    private static void stopHttp() { if (http != null) http.stop(0); http = null; }
}
