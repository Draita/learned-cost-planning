package lastnative.mod;

import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import lastnative.core.Organism;
import net.minecraft.core.HolderLookup;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.world.level.saveddata.SavedData;

/** Every organism by id, tombstones included, stored on the overworld. Json lives in byte arrays: NBT strings cap at 64 KiB. */
public class OrganismData extends SavedData {
    public static final String KEY = "last_native_organism";
    public final Map<String, Organism> all = new LinkedHashMap<>();

    public static SavedData.Factory<OrganismData> factory() { return new SavedData.Factory<>(OrganismData::new, OrganismData::load, null); }

    public static OrganismData load(CompoundTag t, HolderLookup.Provider p) {
        OrganismData d = new OrganismData();
        if (t.contains("o")) d.put(t.getByteArray("o")); // the single-organism save form
        for (Tag e : t.getList("all", Tag.TAG_COMPOUND)) d.put(((CompoundTag) e).getByteArray("o"));
        return d;
    }

    private void put(byte[] json) {
        Organism o = Organism.load(new String(json, StandardCharsets.UTF_8));
        if (o != null) all.put(o.id, o);
    }

    @Override public CompoundTag save(CompoundTag t, HolderLookup.Provider p) {
        ListTag list = new ListTag();
        for (Organism o : all.values()) {
            CompoundTag e = new CompoundTag();
            e.putByteArray("o", o.save().getBytes(StandardCharsets.UTF_8));
            list.add(e);
        }
        t.put("all", list);
        return t;
    }
}
