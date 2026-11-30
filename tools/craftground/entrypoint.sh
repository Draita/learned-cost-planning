#!/bin/sh
# Turns the baked last-native CraftGround image into a GOAP one, on container-local copies only.
set -eu
cd /opt/craftground
rm -f local-mods/*.jar core-lib/*.jar src/main/java/FixtureLandmarks.java
sed -i '/"FixtureLandmarks",\?$/d; /"last_native:landmarks"/d' src/main/resources/fabric.mod.json
cp /input/*.jar local-mods/
# The mods target 1.21.1 and GeckoLib 4.7; the runtime is 1.21 with 4.5.8.
python - <<'EOF'
import json, pathlib, zipfile
for jar in pathlib.Path('local-mods').glob('*.jar'):
    if jar.name.startswith('geckolib'):
        continue
    out = jar.with_suffix('.tmp')
    with zipfile.ZipFile(jar) as a, zipfile.ZipFile(out, 'w') as b:
        for info in a.infolist():
            data = a.read(info)
            if info.filename == 'fabric.mod.json':
                meta = json.loads(data)
                for k in meta.get('depends', {}):
                    if k != 'java':
                        meta['depends'][k] = '*'
                data = json.dumps(meta).encode()
            b.writestr(info, data)
    out.replace(jar)
EOF
# Loom's dev client picks a random PlayerNNN name each run; the offline UUID follows the name and keys the predictor state.
grep -q GoapPlayer build.gradle || printf '\nloom { runs { client { programArgs "--username", "GoapPlayer" } } }\n' >> build.gradle
[ -z "${FABRIC_API:-}" ] || sed -i "s/^\([[:space:]]*fabric_version[[:space:]]*=\).*/\1$FABRIC_API/" gradle.properties
exec "$@"
