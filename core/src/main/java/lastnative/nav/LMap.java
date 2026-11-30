package lastnative.nav;

/** Open-addressing long-keyed map with a mixed hash (the packed cell keys collide badly in java.util.HashMap). Values must be non-null. */
final class LMap<V> {
    private long[] keys = new long[256]; // const: initial capacity
    private Object[] vals = new Object[256]; // const: initial capacity
    private int size;

    private static int slot(long k, int mask) { long z = k * 0x9E3779B97F4A7C15L; return (int) (z ^ (z >>> 32)) & mask; } // const: golden ratio hash shift

    @SuppressWarnings("unchecked")
    V get(long k) {
        int m = keys.length - 1;
        for (int i = slot(k, m); vals[i] != null; i = (i + 1) & m) if (keys[i] == k) return (V) vals[i];
        return null;
    }

    void put(long k, V v) {
        if (size * 2 >= keys.length) grow();
        int m = keys.length - 1, i = slot(k, m);
        while (vals[i] != null && keys[i] != k) i = (i + 1) & m;
        if (vals[i] == null) size++;
        keys[i] = k; vals[i] = v;
    }

    /** True if k was not present (only for LMap<Object>). */
    @SuppressWarnings("unchecked")
    boolean add(long k) { if (get(k) != null) return false; put(k, (V) Boolean.TRUE); return true; }

    @SuppressWarnings("unchecked")
    private void grow() {
        long[] ok = keys; Object[] ov = vals;
        keys = new long[ok.length * 2]; vals = new Object[ok.length * 2]; size = 0;
        for (int i = 0; i < ok.length; i++) if (ov[i] != null) put(ok[i], (V) ov[i]);
    }
}
