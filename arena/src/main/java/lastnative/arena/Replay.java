package lastnative.arena;

import com.google.gson.*;
import java.nio.file.*;
import java.util.*;
import lastnative.core.Api.Vec;

/**
 * Opt-in round recorder (ArenaConfig.record = N rounds, `--record N`). Arena calls frame() every tick, event() on hits/attacks and end() once per
 * round, only when `arena.rec != null`. Records every 2nd tick; end() writes <dir>/<prefix>round-<n>.html (self-contained, JSON embedded) and
 * rewrites <dir>/index.html. One instance serves many rounds (end() resets it). Hits are also derived from hp drops, so event() is optional.
 * event kinds from Arena: hit (who = Echo uid: the player hit it; who = player id: an Echo hit the player), attack (Echo wind-up start); stored in the JSON, the viewer's red rings come from hp drops.
 */
final class Replay {
    static final String[] STATES = {"idle", "hunt", "flank", "ambush", "attack", "flee", "dead"};
    static final Gson G = new Gson();
    final Path dir; final String prefix;
    private final List<Object> frames = new ArrayList<>(), events = new ArrayList<>();
    private final Map<String, Integer> ids = new LinkedHashMap<>();
    private final List<String[]> index = new ArrayList<>();
    private Room room; private int[] map; private String gear;

    Replay(Path dir, String prefix) { this.dir = dir; this.prefix = prefix == null ? "" : prefix; }
    Replay(Path dir) { this(dir, ""); }

    private static double r1(double v) { return Math.round(v * 10) / 10.0; }
    private static Object fld(Object o, String n) { try { return o.getClass().getDeclaredField(n).get(o); } catch (ReflectiveOperationException | RuntimeException e) { return null; } }

    void frame(Arena a, long now) {
        if (now % 2 != 0 || a.players.isEmpty()) return;
        if (room != a.room) { room = a.room; map = heights(room); }
        Player p = a.players.get(0);
        if (gear == null) gear = String.valueOf(fld(p, "tier") != null ? fld(p, "tier") : fld(p, "gear") != null ? fld(p, "gear") : a.c.gear);
        List<Object> es = new ArrayList<>();
        for (Echo e : a.echoes) {
            int id = ids.computeIfAbsent(e.uid.toString(), k -> ids.size());
            es.add(new double[] {id, r1(e.pos.x()), r1(e.pos.y()), r1(e.pos.z()), r1(Math.toDegrees(Math.atan2(e.look.z(), e.look.x()))), r1(e.hp), state(e), e.windup});
        }
        Vec l = p.look();
        frames.add(new Object[] {now, r1(p.pos.x()), r1(p.pos.y()), r1(p.pos.z()), r1(Math.toDegrees(Math.atan2(l.z(), l.x()))), r1(p.hp), es});
    }

    void event(String kind, String who, long now) {
        events.add(new Object[] {now, kind, ids.getOrDefault(who, -1)});
    }

    private static int state(Echo e) {
        if (e.hp <= 0) return 6;
        String act = e.issued != null && e.issued.act() != null ? e.issued.act().name() : "";
        if (e.windup > 0 || act.equals("ATTACK")) return 4;
        if (e.activity == lastnative.echo.Activity.WITHDRAW || e.activity == lastnative.echo.Activity.RECOVER || act.matches("DISENGAGE|ESCAPE|RETREAT|WITHDRAW|RECOVER|REST")) return 5;
        if (act.matches("INTERCEPT|REPOSITION")) return 2;
        if (act.matches("OBSERVE_FROM_COVER|FOLLOW_UNSEEN|FREEZE|FIND_CONCEALMENT|MONITOR_ENTRANCE|LISTEN")) return 3;
        return e.activity == lastnative.echo.Activity.HUNT ? 1 : 0;
    }

    /** Per column: top block height above Room.Y0 (0..31) * 4 + type (0 stone, 1 log, 2 leaves, 3 water, 4 other). */
    private static int[] heights(Room r) {
        int[] m = new int[r.w * r.d];
        for (int i = 0; i < r.w; i++) for (int k = 0; k < r.d; k++) {
            int v = 0;
            for (int y = Room.Y0 + Room.H - 1; y >= Room.Y0; y--) {
                byte t = r.at(r.x0 + i, y, r.z0 + k);
                if (t == Room.AIR) continue;
                v = (y - Room.Y0) * 5 + (t == Room.STONE ? 0 : t == Room.LOG ? 1 : t == Room.LEAVES ? 2 : t == Room.WATER ? 3 : 4);
                break;
            }
            m[i * r.d + k] = v;
        }
        return m;
    }

    /** x,z paths of the round for BigViz.room: [0] = player, then one per Echo (up to its death). */
    private List<double[]> paths() {
        List<List<Double>> ps = new ArrayList<>(); ps.add(new ArrayList<>());
        for (Object o : frames) {
            Object[] f = (Object[]) o; ps.get(0).add((Double) f[1]); ps.get(0).add((Double) f[3]);
            for (Object e : (List<?>) f[6]) {
                double[] q = (double[]) e; int id = (int) q[0] + 1;
                while (ps.size() <= id) ps.add(new ArrayList<>());
                if (q[6] != 6) { ps.get(id).add(q[1]); ps.get(id).add(q[3]); }
            }
        }
        List<double[]> out = new ArrayList<>();
        for (List<Double> p : ps) out.add(p.stream().mapToDouble(Double::doubleValue).toArray());
        return out;
    }

    void end(Arena a, int round, String outcome) {
        if (frames.isEmpty()) return;
        Map<String, Object> d = new LinkedHashMap<>();
        d.put("round", round); d.put("outcome", outcome); d.put("gear", gear); d.put("ticks", ((Object[]) frames.get(frames.size() - 1))[0]);
        d.put("w", room.w); d.put("x0", room.x0); d.put("z0", room.z0); d.put("d", room.d); d.put("map", map); d.put("states", STATES); d.put("frames", frames); d.put("ev", events);
        d.put("pmax", a.c.playerHealth); d.put("emax", a.eHealth());
        String name = prefix + "round-" + round + ".html";
        try {
            Files.createDirectories(dir);
            Files.writeString(dir.resolve(name), TEMPLATE.replace("%JSON%", G.toJson(d)));
            BigViz.room(room, dir, prefix + "round-" + round, paths());
            index.removeIf(r -> r[0].equals(name));
            index.add(new String[] {name, String.valueOf(round), outcome, String.valueOf(d.get("ticks")), String.valueOf(gear)});
            StringBuilder b = new StringBuilder("<!doctype html><meta charset=utf-8><title>arena replays</title><body style='background:#111;color:#ddd;font:14px monospace'><h3>Arena replays</h3><table cellpadding=6><tr><th>round<th>outcome<th>ticks<th>gear");
            for (String[] r : index) b.append("<tr><td><a style=color:#8cf href='").append(r[0]).append("'>").append(r[1]).append("</a><td>").append(r[2]).append("<td>").append(r[3]).append("<td>").append(r[4]);
            Files.writeString(dir.resolve(prefix.isEmpty() ? "index.html" : prefix + "index.html"), b.toString());
        } catch (java.io.IOException e) { throw new java.io.UncheckedIOException(e); }
        frames.clear(); events.clear(); ids.clear(); gear = null;
    }

    static final String TEMPLATE = """
<!doctype html><meta charset=utf-8><title>arena replay</title>
<style>body{margin:0;background:#111;color:#ddd;font:13px monospace}#bar{padding:6px;display:flex;gap:8px;align-items:center}#sl{flex:1}#ov{position:absolute;left:10px;top:44px;background:#000b;padding:6px;white-space:pre;pointer-events:none}canvas{display:block;margin:auto}button{background:#333;color:#ddd;border:1px solid #666}button.on{background:#68a}</style>
<div id=bar><button id=pp>pause</button><button class=sp data-s=1>1x</button><button class=sp data-s=4>4x</button><button class=sp data-s=16>16x</button><input id=sl type=range min=0 value=0></div><div id=ov></div><canvas id=c></canvas>
<script>
const D=%JSON%,F=D.frames,X0=D.x0,Z0=D.z0,S=Math.max(1,Math.floor(Math.min(1000/D.w,760/D.d))),C=document.getElementById('c'),X=C.getContext('2d');
C.width=D.w*S;C.height=D.d*S;
const COL=['#888','#fd4','#f90','#b6f','#f33','#4af','#444'],bg=document.createElement('canvas');bg.width=D.w;bg.height=D.d;
{const g=bg.getContext('2d'),im=g.createImageData(D.w,D.d);let lo=99,hi=0;for(const v of D.map){const h=Math.floor(v/5);if(h<lo)lo=h;}
for(let i=0;i<D.map.length;i++){const v=D.map[i],h=Math.floor(v/5),t=v%5,k=Math.min(1,Math.max(0,(h-lo)/10)),x=i/D.d|0,z=i%D.d,o=(z*D.w+x)*4;
const c=t==3?[40,90,200]:t==2?[30+40*k,110+60*k,40]:t==1?[110,75,40]:[70+130*k,70+130*k,75+130*k];im.data.set([c[0],c[1],c[2],255],o);}
g.putImageData(im,0,0);}
let i=0,sp=1,play=true,last=performance.now();const sl=document.getElementById('sl'),ov=document.getElementById('ov');sl.max=F.length-1;
document.getElementById('pp').onclick=e=>{play=!play;e.target.textContent=play?'pause':'play'};
document.querySelectorAll('.sp').forEach(b=>{b.onclick=()=>{sp=+b.dataset.s;document.querySelectorAll('.sp').forEach(x=>x.classList.toggle('on',x==b))};});
sl.oninput=()=>{i=+sl.value;draw()};
function hurt(k,f){for(let j=1;j<=3&&k-j>=0;j++)if(f(F[k-j+1])<f(F[k-j])-.01)return 1;return 0}
function draw(){const k=Math.floor(i),f=F[k];X.imageSmoothingEnabled=false;X.drawImage(bg,0,0,C.width,C.height);
for(let n=Math.max(0,k-12);n<=k;n++){const a=F[n][6];X.fillStyle='#fff3';for(const e of a)if(e[6]<6)X.fillRect((e[1]-X0)*S-1,(e[3]-Z0)*S-1,2,2);}
for(const e of f[6]){const x=(e[1]-X0)*S,z=(e[3]-Z0)*S;if(e[6]==6){X.strokeStyle='#666';X.beginPath();X.moveTo(x-3,z-3);X.lineTo(x+3,z+3);X.moveTo(x+3,z-3);X.lineTo(x-3,z+3);X.stroke();continue}
X.fillStyle=COL[e[6]];X.beginPath();X.arc(x,z,Math.max(3,S*.45),0,7);X.fill();
if(k&&hurt(k,q=>(q[6].find(r=>r[0]==e[0])||[0,0,0,0,0,0])[5])){X.strokeStyle='#f00';X.lineWidth=2;X.beginPath();X.arc(x,z,Math.max(6,S),0,7);X.stroke();X.lineWidth=1}
X.fillStyle='#000';X.fillRect(x-7,z-10,14,3);X.fillStyle='#4c4';X.fillRect(x-7,z-10,14*Math.max(0,e[5])/D.emax,3);X.fillStyle='#fff';X.font='9px monospace';X.fillText(e[0],x+5,z-6);}
const x=(f[1]-X0)*S,z=(f[3]-Z0)*S,a=f[4]*Math.PI/180;X.fillStyle='#fff4';X.beginPath();X.moveTo(x,z);X.arc(x,z,8*S,a-.6,a+.6);X.fill();
X.fillStyle='#fff';X.beginPath();X.arc(x,z,Math.max(3,S*.5),0,7);X.fill();
if(k&&hurt(k,q=>q[5])){X.strokeStyle='#f00';X.lineWidth=3;X.beginPath();X.arc(x,z,Math.max(8,S*1.5),0,7);X.stroke();X.lineWidth=1}
const live=f[6].filter(e=>e[5]>0).length,cnt={};f[6].forEach(e=>{if(e[5]>0)cnt[D.states[e[6]]]=(cnt[D.states[e[6]]]||0)+1});
ov.textContent=`tick ${f[0]}/${D.ticks}  round ${D.round}  outcome: ${D.outcome}\\ngear: ${D.gear||'-'}  player hp ${f[5]}/${D.pmax}  echoes ${live}\\n`+D.states.slice(0,6).map((s,j)=>s+':'+(cnt[s]||0)).join(' ');sl.value=k;}
function loop(t){if(play){i=Math.max(0,Math.min(F.length-1,i+Math.max(0,t-last)/100*sp));}last=t;draw();requestAnimationFrame(loop)}requestAnimationFrame(loop);
</script>
""";
}
