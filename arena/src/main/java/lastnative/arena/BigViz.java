package lastnative.arena;

import java.awt.image.BufferedImage;
import java.nio.file.*;
import javax.imageio.ImageIO;

/** terrain.png / caves.png / caveslice.png and map.html for BigMap. */
final class BigViz {
    private BigViz() {}
    static final int[][] BIOME = {{150, 205, 100}, {40, 105, 50}, {140, 125, 105}, {232, 212, 140}, {85, 125, 100}};

    static void images(BigTerrain t, Path dir) throws java.io.IOException {
        int S = t.size, out = Math.min(1024, S), f = S / out;
        BufferedImage ter = new BufferedImage(out, out, BufferedImage.TYPE_INT_RGB), cav = new BufferedImage(out, out, BufferedImage.TYPE_INT_RGB);
        for (int j = 0; j < out; j++) for (int i = 0; i < out; i++) {
            int x = i * f, z = j * f, h = t.surfaceY(x, z);
            int rgb;
            if (h < BigTerrain.SEA) {
                double d = Math.min(1, (BigTerrain.SEA - h) / 30.0);
                rgb = rgb((int) (50 - 30 * d), (int) (110 - 50 * d), (int) (200 - 60 * d));
            } else {
                int[] c = BIOME[t.biome(x, z).ordinal()];
                double shade = .7 + (h - BigTerrain.SEA) / 40.0 * .5 + (t.surfaceY(x - f, z - f) - h) * .02;
                shade = Math.max(.4, Math.min(1.3, shade));
                rgb = rgb((int) (c[0] * shade), (int) (c[1] * shade), (int) (c[2] * shade));
            }
            ter.setRGB(i, j, rgb);
            int m = 0;
            for (int dz = 0; dz < f; dz++) for (int dx = 0; dx < f; dx++) m = Math.max(m, t.caveCol[(z + dz) * S + x + dx]);
            double q = Math.min(1, m / 24.0);
            cav.setRGB(i, j, m == 0 ? 0x101010 : rgb((int) (255 * q), (int) (200 * Math.sqrt(q)), 40));
        }
        for (int p = t.trunks.nextSetBit(0); p >= 0; p = t.trunks.nextSetBit(p + 1)) {
            int x = p % S / f, z = p / S / f;
            if (x < out && z < out && t.surfaceY(x * f, z * f) >= BigTerrain.SEA) ter.setRGB(x, z, rgb(15, 55, 15));
        }
        ImageIO.write(ter, "png", dir.resolve("terrain.png").toFile());
        if (S > out) ImageIO.write(full(t), "png", dir.resolve("terrain_full.png").toFile()); else ImageIO.write(ter, "png", dir.resolve("terrain_full.png").toFile());
        data(t, dir.resolve("terrain_data.js"));
        ImageIO.write(cav, "png", dir.resolve("caves.png").toFile());
        slice(t, dir.resolve("caveslice.png"), 0, S, 4);
        int w = Math.min(S, 320);
        slice(t, dir.resolve("caveslice_zoom.png"), S / 2 - w / 2, w, 6);
    }

    static BufferedImage full(BigTerrain t) {
        int S = t.size;
        BufferedImage im = new BufferedImage(S, S, BufferedImage.TYPE_INT_RGB);
        for (int z = 0; z < S; z++) for (int x = 0; x < S; x++) {
            int h = t.surfaceY(x, z), rgb;
            if (h < BigTerrain.SEA) { double d = Math.min(1, (BigTerrain.SEA - h) / 30.0); rgb = rgb((int) (50 - 30 * d), (int) (110 - 50 * d), (int) (200 - 60 * d)); }
            else {
                int[] c = BIOME[t.biome(x, z).ordinal()];
                double shade = Math.max(.4, Math.min(1.3, .7 + (h - BigTerrain.SEA) / 40.0 * .5 + (t.surfaceY(x - 1, z - 1) - h) * .02));
                rgb = rgb((int) (c[0] * shade), (int) (c[1] * shade), (int) (c[2] * shade));
            }
            im.setRGB(x, z, rgb);
        }
        for (int p = t.trunks.nextSetBit(0); p >= 0; p = t.trunks.nextSetBit(p + 1)) if (t.surfaceY(p % S, p / S) >= BigTerrain.SEA) im.setRGB(p % S, p / S, rgb(15, 55, 15));
        return im;
    }

    /** Per column 3 bytes (biome | tree<<3, surface y, cave voxels), zlib + base64 in a js constant (file:// safe). */
    static void data(BigTerrain t, Path file) throws java.io.IOException {
        int S = t.size; byte[] raw = new byte[S * S * 3];
        for (int z = 0; z < S; z++) for (int x = 0; x < S; x++) {
            int p = z * S + x;
            raw[p * 3] = (byte) (t.biome(x, z).ordinal() | (t.trunks.get(p) ? 8 : 0));
            raw[p * 3 + 1] = (byte) t.surfaceY(x, z);
            raw[p * 3 + 2] = (byte) Math.min(255, t.caveCol[p]);
        }
        var def = new java.util.zip.Deflater(9); def.setInput(raw); def.finish();
        var bo = new java.io.ByteArrayOutputStream(); byte[] buf = new byte[1 << 16];
        while (!def.finished()) bo.write(buf, 0, def.deflate(buf));
        Files.writeString(file, "const TD=\"" + java.util.Base64.getEncoder().encodeToString(bo.toByteArray()) + "\";\n");
    }

    static void slice(BigTerrain t, Path file, int x0, int w, int sc) throws java.io.IOException {
        int z = t.size / 2, H = BigTerrain.H;
        BufferedImage im = new BufferedImage(w * (sc > 4 ? sc : 1), H * sc, BufferedImage.TYPE_INT_RGB);
        int sx = im.getWidth() / w;
        for (int i = 0; i < w; i++) {
            int x = x0 + i, surf = t.surfaceY(x, z);
            for (int y = 0; y < H; y++) {
                byte b = t.at(x, y, z);
                int c = switch (b) {
                    case BigTerrain.STONE -> rgb(120, 120, 120); case BigTerrain.DIRT -> rgb(115, 80, 50); case BigTerrain.GRASS -> rgb(80, 160, 60);
                    case BigTerrain.SAND -> rgb(220, 205, 140); case BigTerrain.WATER -> rgb(50, 100, 210); case BigTerrain.LOG -> rgb(90, 60, 30);
                    case BigTerrain.LEAVES -> rgb(30, 100, 30);
                    default -> y <= surf ? rgb(0, 0, 0) : rgb(170, 210, 245);
                };
                for (int dy = 0; dy < sc; dy++) for (int dx = 0; dx < sx; dx++) im.setRGB(i * sx + dx, (H - 1 - y) * sc + dy, c);
            }
        }
        ImageIO.write(im, "png", file.toFile());
    }

    /** The BigMap look for one Arena room: <name>-terrain.png (biome tint, hill shading, water depth, tree canopies, nests, and the round's
     *  player/Echo paths when given: [0] = player, rest = Echoes, each x,z,x,z,...) and <name>-slice.png (cross-section through the middle). */
    static void room(Room r, Path dir, String name, java.util.List<double[]> paths) throws java.io.IOException {
        int W = r.w, D = r.d, sc = Math.max(2, 800 / Math.max(W, D));
        BufferedImage im = new BufferedImage(W * sc, D * sc, BufferedImage.TYPE_INT_RGB);
        for (int i = 0; i < W; i++) for (int k = 0; k < D; k++) {
            int c = i * D + k, g = r.gh[c], gn = i > 0 && k > 0 ? r.gh[c - D - 1] : g, top = Room.Y0, wet = 0; byte t = Room.AIR;
            for (int y = Room.Y0 + Room.H - 1; y >= Room.Y0; y--) { byte b = r.at(r.x0 + i, y, r.z0 + k); if (b != Room.AIR) { top = y; t = b; break; } }
            if (t == Room.WATER) for (int y = top; y >= Room.Y0 && r.at(r.x0 + i, y, r.z0 + k) == Room.WATER; y--) wet++;
            double sh = Math.max(.45, Math.min(1.3, .8 + (g - Room.FLOOR) / 12.0 * .45 + (gn - g) * .08));
            int[] bc = BIOME[r.biome[c]];
            int px = switch (t) {
                case Room.WATER -> { double q = Math.min(1, wet / 5.0); yield rgb((int) (60 - 40 * q), (int) (120 - 60 * q), (int) (205 - 65 * q)); }
                case Room.LEAVES -> rgb((int) (30 * sh + (top - g) * 2), (int) (95 * sh + (top - g) * 3), (int) (30 * sh));
                case Room.LOG -> rgb(70, 50, 25);
                case Room.LAVA, Room.FIRE -> rgb(240, 110, 20);
                case Room.STONE -> i == 0 || k == 0 || i == W - 1 || k == D - 1 ? rgb(40, 40, 40) : top >= g ? rgb((int) (150 * sh), (int) (150 * sh), (int) (155 * sh)) : rgb((int) (bc[0] * sh), (int) (bc[1] * sh), (int) (bc[2] * sh));
                default -> top >= g ? rgb(160, 120, 70) : rgb((int) (bc[0] * sh), (int) (bc[1] * sh), (int) (bc[2] * sh));
            };
            for (int a = 0; a < sc; a++) for (int b = 0; b < sc; b++) im.setRGB(i * sc + a, k * sc + b, px);
        }
        var g2 = im.createGraphics();
        g2.setRenderingHint(java.awt.RenderingHints.KEY_ANTIALIASING, java.awt.RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setStroke(new java.awt.BasicStroke(Math.max(1.5f, sc * .45f), java.awt.BasicStroke.CAP_ROUND, java.awt.BasicStroke.JOIN_ROUND));
        if (paths != null) for (int n = paths.size() - 1; n >= 0; n--) {
            double[] p = paths.get(n); if (p.length < 4) continue;
            g2.setColor(n == 0 ? java.awt.Color.WHITE : new java.awt.Color(230, 40, 40, 190));
            var pl = new java.awt.geom.Path2D.Double(); pl.moveTo((p[0] - r.x0) * sc, (p[1] - r.z0) * sc);
            for (int j = 2; j < p.length; j += 2) pl.lineTo((p[j] - r.x0) * sc, (p[j + 1] - r.z0) * sc);
            g2.draw(pl);
            int ex = (int) ((p[p.length - 2] - r.x0) * sc), ez = (int) ((p[p.length - 1] - r.z0) * sc), s = Math.max(5, sc * 2);
            g2.fillOval(ex - s / 2, ez - s / 2, s, s);
        }
        g2.setColor(new java.awt.Color(150, 60, 200));
        for (var v : r.nests) { int s = Math.max(8, sc * 3); g2.fillRect((int) ((v.x() - r.x0) * sc) - s / 2, (int) ((v.z() - r.z0) * sc) - s / 2, s, s); }
        g2.dispose();
        ImageIO.write(im, "png", dir.resolve(name + "-terrain.png").toFile());
        int z = r.z0 + D / 2, ss = Math.max(3, 1000 / W), yt = Room.FLOOR;
        for (int i = 0; i < W; i++) for (int y = Room.Y0 + Room.H - 1; y > yt; y--) if (r.at(r.x0 + i, y, z) != Room.AIR && i > 0 && i < W - 1) { yt = y; break; }
        yt = Math.min(Room.Y0 + Room.H - 1, yt + 3); // no empty sky above the tallest tree
        BufferedImage sl = new BufferedImage(W * ss, (yt - Room.Y0 + 1) * ss, BufferedImage.TYPE_INT_RGB);
        for (int i = 0; i < W; i++) {
            int g = r.gh[i * D + D / 2], bio = r.biome[i * D + D / 2];
            for (int y = Room.Y0; y <= yt; y++) {
                byte b = r.at(r.x0 + i, y, z);
                int c = switch (b) {
                    case Room.STONE -> y == g - 1 ? (bio == Room.DESERT ? rgb(220, 205, 140) : rgb(80, 160, 60)) : y >= g - 3 && y < g ? rgb(115, 80, 50) : rgb(120, 120, 120);
                    case Room.WATER -> rgb(50, 100, 210); case Room.LOG -> rgb(90, 60, 30); case Room.LEAVES -> rgb(30, 100, 30);
                    case Room.LAVA, Room.FIRE -> rgb(240, 110, 20);
                    case Room.AIR -> y < g ? rgb(0, 0, 0) : rgb(170, 210, 245);
                    default -> rgb(160, 120, 70);
                };
                for (int a = 0; a < ss; a++) for (int e = 0; e < ss; e++) sl.setRGB(i * ss + a, (yt - y) * ss + e, c);
            }
        }
        ImageIO.write(sl, "png", dir.resolve(name + "-slice.png").toFile());
    }

    static int rgb(int r, int g, int b) { return (Math.max(0, Math.min(255, r)) << 16) | (Math.max(0, Math.min(255, g)) << 8) | Math.max(0, Math.min(255, b)); }

    static String html(String title, int size, int region, double sight) {
        return TEMPLATE.replace("@TITLE@", title).replace("@S@", "" + size).replace("@R@", "" + region).replace("@SIGHT@", "" + sight);
    }

    static final String TEMPLATE = """
<!doctype html><meta charset=utf-8><title>@TITLE@</title>
<style>
html,body{margin:0;height:100%;background:#111;color:#ddd;font:12px sans-serif;overflow:hidden}
#top{position:absolute;left:0;right:0;top:0;z-index:6;background:#1b1b1b;padding:4px 8px;box-sizing:border-box;border-bottom:1px solid #333}
#top .row{display:flex;gap:10px;align-items:center;margin-bottom:3px;flex-wrap:wrap}
#c{position:absolute;left:0;top:54px;cursor:grab}
#side{position:absolute;right:0;top:54px;bottom:0;width:270px;background:rgba(20,20,20,.92);overflow-y:auto;padding:6px;box-sizing:border-box;border-left:1px solid #333}
#side h4{margin:8px 0 3px;font-size:12px;color:#fff}
.ev{padding:1px 3px;cursor:pointer;border-radius:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.ev:hover{background:#333}.ev.cur{background:#343}
.sw{display:inline-block;width:10px;height:10px;margin-right:4px;vertical-align:middle;border:1px solid #000}
#tip{position:absolute;pointer-events:none;background:rgba(0,0,0,.85);border:1px solid #666;padding:3px 6px;display:none;white-space:pre;z-index:5}
#stats{color:#fff}
label{white-space:nowrap}
</style>
<div id=top>
<div class=row><b>@TITLE@</b> <button id=play>play</button> <input id=sl type=range min=0 value=0 style="width:420px"> speed <select id=spd></select> <span id=tl></span> <span id=stats></span></div>
<div class=row id=lay></div>
</div>
<canvas id=c></canvas>
<div id=side><h4>Biomes</h4><div id=leg></div><h4>Echo activity</h4><div id=leg2></div><h4>Cell fill</h4><select id=fm><option value=0>fill: pop/cap</option><option value=1>fill: age occupied</option><option value=2 selected>fill: clan</option></select><div id=leg3></div><h4>Distance bands (from player)</h4><div id=leg4></div><h4>Events (click to jump)</h4><div id=log></div></div>
<div id=tip></div>
<script src="frames.js"></script><script src="hives.js"></script><script src="terrain_data.js"></script>
<script>
const S=@S@,R=@R@,SIGHT=@SIGHT@,LOAD=160,SEA=40,G=Math.max(1,Math.round(S/R));
const BIO=['plains','forest','hills','desert','swamp'],BC=[[150,205,100],[40,105,50],[140,125,105],[232,212,140],[85,125,100]];
const ACT=['none','explore','expand','hunt'],AC=['#bbb','#999','#f90','#f22'];
const cv=document.getElementById('c'),x=cv.getContext('2d'),sl=document.getElementById('sl'),$=id=>document.getElementById(id);
let W,H,view={cx:S/2,cz:S/2,s:.5},fi=0,D=null,baseC=null,caveC=null,dirty=true,playing=false,follow=false;
sl.max=FR.length-1;
const LAYERS=[['biomes',1],['height',1],['water',1],['trees',1],['caves',0],['cells',1],['echoes',1],['sights',1],['hunts',1],['trail',1],['radii',1],['hives',1],['wars',1]];
const on={};const lay=$('lay');
for(const[n,d]of LAYERS){on[n]=!!d;const l=document.createElement('label');l.innerHTML='<input type=checkbox '+(d?'checked':'')+'> '+n;l.firstChild.onchange=e=>{on[n]=e.target.checked;if(n=='biomes'||n=='height'||n=='water')buildBase();dirty=true};lay.appendChild(l);}
lay.insertAdjacentHTML('beforeend','<label>cave opacity <input id=co type=range min=0 max=100 value=60 style="width:70px"></label><label><input id=fol type=checkbox> follow player</label><button id=rst>reset view</button>');
$('co').oninput=()=>dirty=true;$('fol').onchange=e=>{follow=e.target.checked;dirty=true};
$('rst').onclick=()=>{fitView();dirty=true};
$('leg').innerHTML=BIO.map((n,i)=>'<div><span class=sw style="background:rgb('+BC[i]+')"></span>'+n+'</div>').join('')+'<div><span class=sw style="background:rgb(40,90,170)"></span>water</div><div><span class=sw style="background:rgb(15,55,15)"></span>tree (zoom>=2)</div>';
$('leg2').innerHTML=[3,2,1].map(i=>'<div><span class=sw style="background:'+AC[i]+'"></span>'+ACT[i]+'</div>').join('')+'<div>yellow line = sighting, magenta = hunt rally</div><div>cell fill: red low, green full</div>';
$('leg3').innerHTML='<div>clan: tint = clan colour, thick black line = clan border; spire = main hive (points/size = level), triangle = outpost, red flash = war</div><div>age: light = occupied early, dark = late, grey = never</div>';
$('leg4').innerHTML=[['near <256','rgba(255,255,255,.9)'],['mid 256-768','rgba(120,200,255,.9)'],['far >768','rgba(120,120,120,.9)']].map(a=>'<div><span class=sw style="background:'+a[1]+'"></span>'+a[0]+'</div>').join('');
$('fm').onchange=()=>dirty=true;
const spd=$('spd');[1,2,4,8,16,32,64].forEach(v=>spd.add(new Option(v+'x',v)));spd.value=8;
async function load(){
 const b=atob(TD),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);
 const r=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();
 D=new Uint8Array(r);buildBase();buildCave();dirty=true;
}
function buildBase(){
 if(!D)return;
 if(!baseC){baseC=document.createElement('canvas');baseC.width=baseC.height=S;}
 const c=baseC.getContext('2d'),im=c.createImageData(S,S),o=im.data;
 for(let z=0;z<S;z++)for(let q=0;q<S;q++){
  const p=z*S+q,b=D[p*3]&7,h=D[p*3+1];let r,g,bl;
  if(h<SEA&&on.water){const d=Math.min(1,(SEA-h)/30);r=60-40*d;g=120-60*d;bl=205-65*d;}
  else{
   let k=1;if(on.height){const hp=q>0&&z>0?D[((z-1)*S+q-1)*3+1]:h;k=Math.max(.45,Math.min(1.3,.75+(Math.max(h,SEA)-SEA)/40*.45+(hp-h)*.03));}
   if(on.biomes){const cc=BC[b];r=cc[0]*k;g=cc[1]*k;bl=cc[2]*k;}else{r=g=bl=150*k;}
  }
  const i=p*4;o[i]=r;o[i+1]=g;o[i+2]=bl;o[i+3]=255;
 }
 c.putImageData(im,0,0);dirty=true;
}
function buildCave(){
 caveC=document.createElement('canvas');caveC.width=caveC.height=S;
 const c=caveC.getContext('2d'),im=c.createImageData(S,S),o=im.data;
 for(let p=0;p<S*S;p++){const m=D[p*3+2];if(!m)continue;const q=Math.min(1,m/24),i=p*4;o[i]=255*q;o[i+1]=200*Math.sqrt(q);o[i+2]=40;o[i+3]=255;}
 c.putImageData(im,0,0);
}
const EV=[];{
 const seenH=new Set();let lastS=-99,iExp=SIG.indexOf('EXPAND');
 FR.forEach((f,i)=>{
  const Hn=f[5];for(let j=0;j<Hn.length;j+=5){const k=Hn[j]+'_'+Hn[j+4];if(!seenH.has(k)){seenH.add(k);EV.push([i,'HUNT cell '+(Hn[j]%G)+','+Math.floor(Hn[j]/G)+' x'+Hn[j+3],Hn[j+1],Hn[j+2],'#f6f']);}}
  if(f[4].length){if(i-lastS>5)EV.push([i,'SIGHTINGS x'+(f[4].length/2),f[4][0],f[4][1],'#ff6']);lastS=i;}
  const Sn=f[6];for(let j=0;j<Sn.length;j+=3)if(Sn[j]==iExp){const c=Sn[j+1];if(c>=0)EV.push([i,'EXPAND '+(c%G)+','+Math.floor(c/G)+(Sn[j+2]>=0?' -> '+(Sn[j+2]%G)+','+Math.floor(Sn[j+2]/G):''),(c%G+.5)*R,(Math.floor(c/G)+.5)*R,'#fa3']);}
 });
}
const HVI=new Map();HV.forEach((h,i)=>HVI.set(h[0],i));let HC=[],HK=[];
function hvAt(t){let k=Math.floor(t/1200)*1200;while(k>0&&!HVI.has(k))k-=1200;return HV[HVI.has(k)?HVI.get(k):0];}
function hexA(h,a){return 'rgba('+parseInt(h.slice(1,3),16)+','+parseInt(h.slice(3,5),16)+','+parseInt(h.slice(5,7),16)+','+a+')';}
const WB=new Map(),HCOL={WAR:'#f55',CAPTURE:'#fa3',SHATTER:'#f0f',SPLIT:'#0cf',CLAIM:'#9f9',LEVELUP:'#6f6'};
function frameAt(t){let lo=0,hi=FR.length-1;while(lo<hi){const m=(lo+hi)>>1;if(FR[m][0]>=t)hi=m;else lo=m+1;}return lo;}
HEV.forEach(e=>{if(e[1]=='WAR'){if(!WB.has(e[0]))WB.set(e[0],[]);WB.get(e[0]).push(e);}
 EV.push([frameAt(e[0]),e[1]+' '+e[6],(e[2]+.5)*R,(e[3]+.5)*R,HCOL[e[1]]||'#fff']);});
let s_=1;
function spire(cx,cz,r,k,col){const n=4+k;x.beginPath();for(let i=0;i<2*n;i++){const a=i*Math.PI/n-Math.PI/2,rr=i%2?r*.45:r;x[i?'lineTo':'moveTo'](cx+Math.cos(a)*rr,cz+Math.sin(a)*rr);}x.closePath();x.fillStyle=col;x.fill();x.strokeStyle='#000';x.lineWidth=1.5/s_;x.stroke();
 x.beginPath();x.moveTo(cx-r*.22,cz);x.lineTo(cx,cz-r*1.9);x.lineTo(cx+r*.22,cz);x.closePath();x.fillStyle='#fff';x.fill();x.stroke();}
let lastLog=-1;
function drawLog(){
 const lo=fi-40,hi=fi+40;let h='';
 for(let k=0;k<EV.length;k++){const e=EV[k];if(e[0]<lo||e[0]>hi)continue;h+='<div class="ev'+(e[0]<=fi&&e[0]>fi-3?' cur':'')+'" style="color:'+e[4]+'" data-k='+k+'>'+fmt(FR[e[0]][0])+' '+e[1]+'</div>';}
 $('log').innerHTML=h||'(none nearby)';
}
$('log').onclick=ev=>{const d=ev.target.closest('.ev');if(!d)return;const e=EV[+d.dataset.k];setFrame(e[0]);view.cx=e[2];view.cz=e[3];if(view.s<2)view.s=3;$('fol').checked=follow=false;dirty=true;};
function fmt(t){const m=Math.floor(t/1200);return String(Math.floor(m/60)).padStart(2,'0')+':'+String(m%60).padStart(2,'0');}
function setFrame(i){fi=Math.max(0,Math.min(FR.length-1,i));sl.value=fi;dirty=true;}
function resize(){const T=document.getElementById("top").offsetHeight;cv.style.top=T+"px";document.getElementById("side").style.top=T+"px";W=cv.width=innerWidth-270;H=cv.height=innerHeight-T;dirty=true;}
function fitView(){view.s=Math.min(W,H)/S;view.cx=S/2;view.cz=S/2;}
addEventListener('resize',resize);resize();fitView();
cv.onwheel=e=>{e.preventDefault();const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
 const wx=view.cx+(mx-W/2)/view.s,wz=view.cz+(my-H/2)/view.s;
 view.s=Math.max(.2,Math.min(8,view.s*(e.deltaY<0?1.2:1/1.2)));
 view.cx=wx-(mx-W/2)/view.s;view.cz=wz-(my-H/2)/view.s;dirty=true;};
let drag=null;
cv.onmousedown=e=>{drag=[e.clientX,e.clientY,view.cx,view.cz];cv.style.cursor='grabbing';};
addEventListener('mouseup',()=>{drag=null;cv.style.cursor='grab';});
addEventListener('mousemove',e=>{
 if(drag){view.cx=drag[2]-(e.clientX-drag[0])/view.s;view.cz=drag[3]-(e.clientY-drag[1])/view.s;if(follow){follow=false;$('fol').checked=false;}dirty=true;}
 tipAt(e);});
cv.onmouseleave=()=>$('tip').style.display='none';
function tipAt(e){
 const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top,t=$('tip');
 if(mx<0||my<0||mx>W||my>H||!D){t.style.display='none';return;}
 const wx=Math.floor(view.cx+(mx-W/2)/view.s),wz=Math.floor(view.cz+(my-H/2)/view.s);
 if(wx<0||wz<0||wx>=S||wz>=S){t.style.display='none';return;}
 const p=wz*S+wx,cx=Math.floor(wx/R),cz=Math.floor(wz/R),id=cz*G+cx,c=FR[fi][7];
 const y=D[p*3+1];
 t.textContent=(y<SEA?'water':BIO[D[p*3]&7])+(D[p*3]&8?' (tree)':'')+'  x '+wx+' z '+wz+'\\nsurface y '+y+'\\ncell '+cx+','+cz+'  pop/cap '+(c[id*2]<0?'-':c[id*2]+'/'+c[id*2+1])+'\\ncave density '+D[p*3+2]+'\\nclan '+(HC[id]>=0?HC[id]+(HK[id]>0?' main hive lvl '+HK[id]:' outpost (clan lvl '+(-HK[id])+')'):'-');
 t.style.left=(e.clientX+14)+'px';t.style.top=(e.clientY+14)+'px';t.style.display='block';
}
let acc=0,lastT=0;
function loop(ts){
 if(playing){acc+=(ts-lastT)/1000*(+spd.value);while(acc>=1){acc-=1;if(fi>=FR.length-1){playing=false;$('play').textContent='play';break;}fi++;}sl.value=fi;dirty=true;}
 lastT=ts;if(dirty){dirty=false;draw();}requestAnimationFrame(loop);
}
$('play').onclick=()=>{playing=!playing;acc=0;$('play').textContent=playing?'pause':'play';};
sl.oninput=()=>setFrame(+sl.value);
document.addEventListener('keydown',e=>{if(e.code=='Space'){$('play').click();e.preventDefault();}});
function draw(){
 const f=FR[fi];if(follow){view.cx=f[1];view.cz=f[2];}
 const s=view.s;x.setTransform(1,0,0,1,0,0);x.fillStyle='#111';x.fillRect(0,0,W,H);
 x.setTransform(s,0,0,s,W/2-view.cx*s,H/2-view.cz*s);
 x.imageSmoothingEnabled=s<1.5;
 if(baseC)x.drawImage(baseC,0,0);else{x.fillStyle='#333';x.fillRect(0,0,S,S);}
 if(on.caves&&caveC){x.globalAlpha=$('co').value/100;x.drawImage(caveC,0,0);x.globalAlpha=1;}
 const px=f[1],pz=f[2],E=f[3];
 const x0=Math.max(0,Math.floor(view.cx-W/2/s)),x1=Math.min(S-1,Math.ceil(view.cx+W/2/s)),z0=Math.max(0,Math.floor(view.cz-H/2/s)),z1=Math.min(S-1,Math.ceil(view.cz+H/2/s));
 if(on.trees&&s>=2&&D){x.fillStyle='rgb(15,55,15)';for(let z=z0;z<=z1;z++)for(let q=x0;q<=x1;q++)if(D[(z*S+q)*3]&8&&D[(z*S+q)*3+1]>=SEA)x.fillRect(q+.2,z+.2,.6,.6);}
 const C=f[7];s_=s;const hvs=hvAt(f[0]);HC=hvs[1];HK=hvs[2];
 if(on.cells){
  for(let id=0;id<G*G;id++){const cx=id%G,cz=Math.floor(id/G),sz=C[id*2],cap=C[id*2+1];
   if($('fm').value=='1'){const a=f[8]?f[8][id]:-1;if(a>=0&&sz>0){const q=Math.min(1,a/FR[FR.length-1][0]);x.fillStyle='rgba('+Math.round(255-195*q)+','+Math.round(230-200*q)+','+Math.round(60+140*q)+',.7)';}else x.fillStyle='rgba(120,120,120,.35)';x.fillRect(cx*R,cz*R,R,R);}
   else if($('fm').value=='2'){const cl=HC[id*1];if(cl>=0){x.fillStyle=hexA(CL[cl],.45);x.fillRect(cx*R,cz*R,R,R);}else if(sz>=0){x.fillStyle='rgba(120,120,120,.15)';x.fillRect(cx*R,cz*R,R,R);}}
   else if(sz>=0){const r=cap?Math.min(1,sz/cap):0;x.fillStyle='rgba('+Math.round(220*(1-r))+','+Math.round(40+160*r)+',40,.28)';x.fillRect(cx*R,cz*R,R,R);}}
  x.strokeStyle='rgba(0,0,0,.6)';x.lineWidth=1/s;for(let i=0;i<=G;i++){x.beginPath();x.moveTo(i*R,0);x.lineTo(i*R,S);x.moveTo(0,i*R);x.lineTo(S,i*R);x.stroke();}
  if(R*s>=60){x.fillStyle='#fff';x.font=(12/s)+'px sans-serif';x.strokeStyle='#000';x.lineWidth=3/s;
   for(let id=0;id<G*G;id++){const sz=C[id*2];if(sz<0)continue;const t=sz+'/'+C[id*2+1],tx=(id%G)*R+3/s,tz=Math.floor(id/G)*R+14/s;x.strokeText(t,tx,tz);x.fillText(t,tx,tz);}}
 }
 if(on.cells&&$('fm').value=='2'){x.lineWidth=3/s;x.strokeStyle='rgba(0,0,0,.9)';x.beginPath();for(let id=0;id<G*G;id++){const cx=id%G,cz=Math.floor(id/G),a=HC[id];
  if(cx+1<G&&HC[id+1]!=a){x.moveTo((cx+1)*R,cz*R);x.lineTo((cx+1)*R,(cz+1)*R);}
  if(cz+1<G&&HC[id+G]!=a){x.moveTo(cx*R,(cz+1)*R);x.lineTo((cx+1)*R,(cz+1)*R);}}x.stroke();}
 if(on.hives){for(let id=0;id<G*G;id++){const k=HK[id];if(!k||HC[id]<0)continue;const cx=(id%G+.5)*R,cz=(Math.floor(id/G)+.5)*R,col=CL[HC[id]];
  if(k>0){const r=Math.max(R*.05*(.7+.3*k),7/s);spire(cx,cz,r,k,col);if(R*s>=60){x.fillStyle='#fff';x.strokeStyle='#000';x.lineWidth=3/s;x.font=(12/s)+'px sans-serif';x.strokeText('L'+k,cx+r,cz+r);x.fillText('L'+k,cx+r,cz+r);}}
  else{const r=Math.max(R*.025,4/s);x.beginPath();x.moveTo(cx,cz-r);x.lineTo(cx+r,cz+r);x.lineTo(cx-r,cz+r);x.closePath();x.fillStyle=col;x.fill();x.strokeStyle='#000';x.lineWidth=1/s;x.stroke();}}}
 if(on.wars){const t0=Math.floor(f[0]/1200)*1200,age=f[0]-t0,w=WB.get(t0);if(w&&age<600){const al=1-age/600;
  for(const e of w){const ax=(e[2]+.5)*R,az=(e[3]+.5)*R,bx=(e[4]+.5)*R,bz=(e[5]+.5)*R,mx=(ax+bx)/2,mz=(az+bz)/2;
   x.strokeStyle='rgba(255,30,30,'+al+')';x.lineWidth=6/s;x.beginPath();x.moveTo(ax,az);x.lineTo(bx,bz);x.stroke();
   x.fillStyle='rgba(255,60,40,'+(al*.7)+')';x.beginPath();x.arc(mx,mz,Math.max(R*.08*(1.5-al),9/s),0,7);x.fill();}}}
 if(on.trail){x.strokeStyle='rgba(255,255,255,.8)';x.lineWidth=1.5/s;x.beginPath();for(let j=0;j<=fi;j++){const g=FR[j];j?x.lineTo(g[1],g[2]):x.moveTo(g[1],g[2]);}x.stroke();}
 if(on.hunts){const Hn=f[5];
  x.strokeStyle='rgba(255,60,60,.5)';x.lineWidth=1/s;
  for(let j=0;j<Hn.length;j+=5){const cid=Hn[j];for(let k=0;k<E.length;k+=4)if(E[k+3]==3&&E[k+2]==cid){x.beginPath();x.moveTo(E[k],E[k+1]);x.lineTo(Hn[j+1],Hn[j+2]);x.stroke();}}
  x.strokeStyle='#f0f';x.lineWidth=2/s;
  for(let j=0;j<Hn.length;j+=5){x.beginPath();x.arc(Hn[j+1],Hn[j+2],8/s,0,7);x.stroke();x.beginPath();x.moveTo(Hn[j+1]-12/s,Hn[j+2]);x.lineTo(Hn[j+1]+12/s,Hn[j+2]);x.moveTo(Hn[j+1],Hn[j+2]-12/s);x.lineTo(Hn[j+1],Hn[j+2]+12/s);x.stroke();}}
 if(on.sights){x.strokeStyle='#ff0';x.lineWidth=1.5/s;const Sg=f[4];for(let j=0;j<Sg.length;j+=2){x.beginPath();x.moveTo(Sg[j],Sg[j+1]);x.lineTo(px,pz);x.stroke();}}
 if(on.echoes){const rr=Math.max(1.2,3/s);for(let k=0;k<E.length;k+=4){x.fillStyle=AC[E[k+3]];x.beginPath();x.arc(E[k],E[k+1],rr,0,7);x.fill();}}
 if(on.radii){x.setLineDash([]);x.lineWidth=1.5/s;for(const[rr,cl]of[[256,'rgba(255,255,255,.35)'],[768,'rgba(120,200,255,.45)']]){x.strokeStyle=cl;x.beginPath();x.arc(px,pz,rr,0,7);x.stroke();}x.strokeStyle='rgba(255,255,255,.6)';x.setLineDash([6/s,4/s]);x.beginPath();x.arc(px,pz,LOAD,0,7);x.stroke();x.strokeStyle='rgba(255,230,80,.9)';x.beginPath();x.arc(px,pz,SIGHT,0,7);x.stroke();x.setLineDash([]);}
 x.fillStyle='#fff';x.strokeStyle='#000';x.lineWidth=1.5/s;x.beginPath();x.arc(px,pz,5/s,0,7);x.fill();x.stroke();
 let hunting=0;for(let k=3;k<E.length;k+=4)if(E[k]==3)hunting++;
 $('tl').textContent='tick '+f[0]+'  t+'+fmt(f[0])+'  frame '+fi+'/'+(FR.length-1);
 $('stats').textContent='clans '+new Set(HC.filter(v=>v>=0)).size+' | echoes '+E.length/4+' | hunting '+hunting+' | sightings '+f[4].length/2+' | active hunts '+f[5].length/5;
 if(fi!=lastLog){lastLog=fi;drawLog();}
}
requestAnimationFrame(loop);load();
</script>""";
}
