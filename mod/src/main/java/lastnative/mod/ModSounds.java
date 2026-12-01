package lastnative.mod;

import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.sounds.SoundEvent;

public final class ModSounds {
    private ModSounds() {}
    public static final SoundEvent STEP = r("step"), CRAWL = r("crawl"), CLIMB = r("climb"), LAND = r("land"), JUMP = r("jump"), ATTACK = r("attack"),
        HURT = r("hurt"), DEATH = r("death"), BREAK_LIGHT = r("break_light"), BREAK_HEAVY = r("break_heavy"),
        SIGNAL_A = r("signal_a"), SIGNAL_B = r("signal_b"), SIGNAL_C = r("signal_c"), SIGNAL_D = r("signal_d"), SIGNAL_E = r("signal_e"), SIGNAL_F = r("signal_f");
    /** The call sounds A..F, by Signal index. */
    public static final SoundEvent[] SIGNALS = {SIGNAL_A, SIGNAL_B, SIGNAL_C, SIGNAL_D, SIGNAL_E, SIGNAL_F};

    private static SoundEvent r(String n) {
        return Registry.register(BuiltInRegistries.SOUND_EVENT, LastNative.id(n), SoundEvent.createVariableRangeEvent(LastNative.id(n)));
    }
    public static void init() {}
}
