package playerpredictor;

/** The Arena's stand-in for the mod's predictor wrapper: hands the latest flood scan to the predictor so its View carries a Space (room, exits) as in Minecraft. */
public final class ArenaScan {
    private ArenaScan() {}
    public static void set(PlayerPredictor p, FloodSpace.Scan scan) { p.scan = scan; }
}
