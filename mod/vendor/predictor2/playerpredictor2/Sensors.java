package playerpredictor2;

import java.util.List;
import java.util.Map;

/** The original observation contract, independent of Minecraft classes. */
public final class Sensors {
    private Sensors() {}
    public record Snapshot(long tick, int x, int y, int z, Map<String,String> facts,
                           Map<String,Integer> inventory, List<String> actions,
                           PlayerPredictor.Cell gaze, PlayerPredictor.Cell raycast) {
        public Snapshot {
            facts = Map.copyOf(facts);
            inventory = Map.copyOf(inventory);
            actions = List.copyOf(actions);
        }
    }
}
