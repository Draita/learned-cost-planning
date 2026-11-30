package lastnative.mod;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import lastnative.core.Api;
import lastnative.core.Api.Sound;
import lastnative.core.Api.Vec;
import lastnative.core.Api.WorldView;
import lastnative.core.Config;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.tags.TagKey;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.phys.shapes.CollisionContext;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.DoorBlock;
import net.minecraft.world.level.block.SoundType;
import net.minecraft.world.level.block.TrapDoorBlock;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;

/** WorldView over loaded chunks only. Unloaded cells are solid and unbreakable. Cache is bounded and cleared every few ticks. */
public final class McWorld implements WorldView {
    public static final TagKey<Block> UNBREAKABLE = TagKey.create(Registries.BLOCK, LastNative.id("unbreakable_by_organism"));
    record Cell(boolean solid, boolean opaque, double brk, int light, boolean liquid, boolean hazard, double absorb, double loud,
                boolean climb, int door, boolean glass) {}
    private static final Cell WALL = new Cell(true, true, -1, 0, false, false, .5, 1, false, 0, false), AIR = new Cell(false, false, 0, 15, false, false, 0, 1, false, 0, false); // const: sentinel cells, 15 = max light

    public final ServerLevel lv;
    private final Overseer ov;
    private final Map<Long, Cell> cache = new HashMap<>();
    private long coverRevision;

    public McWorld(ServerLevel lv, Overseer ov) { this.lv = lv; this.ov = ov; }
    public void clear() { cache.clear(); }
    public void terrainChanged() { clear(); coverRevision++; }
    @Override public long coverRevision() { return coverRevision; }
    @Override public int placeable(List<String> stacks) {
        int n = 0;
        for (String s : stacks) { ItemStack it = ItemStack.parse(lv.registryAccess(), BodyActions.parse(s)).orElse(ItemStack.EMPTY); if (it.getItem() instanceof BlockItem) n += it.getCount(); }
        return n;
    }
    @Override public boolean loaded(int x, int z) { return lv.getChunkSource().getChunkNow(x >> 4, z >> 4) != null; } // const: chunk shift
    @Override public boolean traversable(int x, int z) {
        return loaded(x, z) && lv.isPositionEntityTicking(new BlockPos(x, 0, z));
    }

    private Cell cell(int x, int y, int z) {
        long k = BlockPos.asLong(x, y, z);
        Cell c = cache.get(k);
        if (c != null) return c;
        c = compute(x, y, z);
        if (c == WALL) return c;
        if (cache.size() >= ov.c.cacheLimit) cache.clear();
        cache.put(k, c);
        return c;
    }

    private Cell compute(int x, int y, int z) {
        if (y < lv.getMinBuildHeight()) return WALL;
        if (y >= lv.getMaxBuildHeight()) return AIR;
        BlockPos p = new BlockPos(x, y, z);
        if (!lv.getWorldBorder().isWithinBounds(p)) return WALL;
        LevelChunk ch = lv.getChunkSource().getChunkNow(x >> 4, z >> 4); // const: chunk shift
        if (ch == null) return WALL;
        BlockState s = ch.getBlockState(p);
        boolean solid = !s.getCollisionShape(lv, p).isEmpty(), liquid = !s.getFluidState().isEmpty();
        boolean opaque = s.canOcclude() || s.is(BlockTags.LEAVES);
        boolean hazard = s.getFluidState().is(FluidTags.LAVA) || s.is(BlockTags.FIRE) || s.is(Blocks.CACTUS) || s.is(Blocks.MAGMA_BLOCK)
            || s.is(Blocks.SWEET_BERRY_BUSH) || s.is(Blocks.WITHER_ROSE) || s.is(Blocks.POWDER_SNOW) || s.is(BlockTags.CAMPFIRES) || s.is(Blocks.COBWEB);
        SoundType st = s.getSoundType();
        Map<String, Double> ab = ov.c.absorbBy, lo = ov.c.loudBy;
        String ak = !solid ? null : s.is(BlockTags.WOOL) || s.is(BlockTags.WOOL_CARPETS) ? "WOOL" : st == SoundType.MOSS || st == SoundType.SNOW || st == SoundType.POWDER_SNOW ? "SOFT"
            : s.is(BlockTags.LEAVES) ? "LEAVES" : st == SoundType.GLASS ? "GLASS" : "OTHER";
        double absorb = ak == null ? 0 : ab.get(ak);
        String lk = st == SoundType.WOOL || st == SoundType.MOSS || st == SoundType.MOSS_CARPET || st == SoundType.SNOW ? "SOFT"
            : st == SoundType.SAND || st == SoundType.GRASS || st == SoundType.SOUL_SAND ? "LOOSE"
            : st == SoundType.GRAVEL || st == SoundType.METAL || st == SoundType.COPPER || st == SoundType.ANVIL || st == SoundType.CHAIN || st == SoundType.LANTERN ? "HARD"
            : st == SoundType.WOOD ? "WOOD" : "OTHER";
        double loud = lo.get(lk);
        boolean glass = BuiltInRegistries.BLOCK.getKey(s.getBlock()).getPath().contains("glass");   // glass, stained, tinted, panes
        return new Cell(solid, opaque, solid ? breakSeconds(s, p) : 0, lv.getMaxLocalRawBrightness(p), liquid, hazard, absorb, loud,
            s.is(BlockTags.CLIMBABLE), doorState(s), glass);
    }

    private static int doorState(BlockState s) { return s.getBlock() instanceof DoorBlock d ? (s.getValue(DoorBlock.OPEN) ? 3 : d.type().canOpenByHand() ? 1 : 2) : s.getBlock() instanceof TrapDoorBlock ? (s.getValue(TrapDoorBlock.OPEN) ? 3 : s.is(Blocks.IRON_TRAPDOOR) ? 2 : 1) : 0; }

    private double breakSeconds(BlockState s, BlockPos p) {
        float h = s.getDestroySpeed(lv, p);
        if (h < 0 || s.is(UNBREAKABLE) || !lv.getGameRules().getBoolean(GameRules.RULE_MOBGRIEFING)) return -1;
        Config c = ov.c;
        if (h >= c.strongHardness) return c.strongBreakSeconds;
        return Math.max(c.minBreakSeconds, h * (s.requiresCorrectToolForDrops() ? c.toolBreakFactor : c.handBreakFactor));
    }

    @Override public boolean solid(int x, int y, int z) { return cell(x, y, z).solid; }
    @Override public boolean visualClear(Vec a, Vec b) {
        return visualRay(a, b, false);
    }
    @Override public boolean visualBlocked(Vec a, Vec b) {
        return !visualRay(a, b, true);
    }
    private boolean visualRay(Vec a, Vec b, boolean unknownClear) {
        var from = Overseer.v3(a);
        var to = Overseer.v3(b);
        return BlockGetter.traverseBlocks(from, to, lv, (level, pos) -> {
            LevelChunk chunk = level.getChunkSource().getChunkNow(pos.getX() >> 4, pos.getZ() >> 4); // const: chunk shift
            if (chunk == null) return unknownClear;
            BlockState state = chunk.getBlockState(pos);
            return state.getVisualShape(level, pos, CollisionContext.empty()).clip(from, to, pos) == null ? null : Boolean.FALSE;
        }, level -> Boolean.TRUE);
    }
    @Override public int sky(int x, int y, int z) {
        if (!loaded(x, z)) return UNKNOWN;   // never force-load: getChunkAt would
        return lv.canSeeSky(new BlockPos(x, y, z)) ? DIRECT : COVER;
    }
    @Override public boolean opaque(int x, int y, int z) { return cell(x, y, z).opaque; }
    @Override public boolean leaves(int x, int y, int z) {
        LevelChunk ch = lv.getChunkSource().getChunkNow(x >> 4, z >> 4); // const: chunk shift
        return ch != null && ch.getBlockState(new BlockPos(x, y, z)).is(BlockTags.LEAVES);
    }
    @Override public double breakSeconds(int x, int y, int z) { return cell(x, y, z).brk; }
    @Override public int light(int x, int y, int z) { return cell(x, y, z).light; }
    @Override public boolean liquid(int x, int y, int z) { return cell(x, y, z).liquid; }
    @Override public boolean hazard(int x, int y, int z) { return cell(x, y, z).hazard; }
    @Override public boolean climbable(int x, int y, int z) { return cell(x, y, z).climb; }
    @Override public int door(int x, int y, int z) { return cell(x, y, z).door; }
    @Override public boolean glass(int x, int y, int z) { return cell(x, y, z).glass; }
    @Override public double absorb(int x, int y, int z) { return cell(x, y, z).absorb; }
    @Override public double loudness(int x, int y, int z) { return cell(x, y, z).loud; }

    @Override public double ambient(Vec p) {
        double a = lv.isRainingAt(BlockPos.containing(p.x(), p.y(), p.z())) ? (lv.isThundering() ? ov.c.thunderAmbient : ov.c.rainAmbient) : 0;
        for (Sound s : ov.sounds)
            if (s.type() == Api.SoundType.BREAK && ov.o.tick - s.tick() < ov.c.breakAmbientTicks && s.pos().dist(p) < ov.c.breakAmbientRadius) a = Math.max(a, ov.c.breakAmbient);
        return a;
    }
}
